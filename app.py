"""Streamlit web application for Aerial Object Classification & Detection."""

import io
import json
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple
import zipfile

import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F

from src.alerts import clear_alert_history, load_alert_history, log_intrusion_alert
from src.config import MODELS_DIR, REPORTS_DIR, SUPPORTED_MODELS, get_device
from src.data_utils import IMAGE_EXTENSIONS, get_transforms
from src.explainability import generate_gradcam
from src.export_model import export_checkpoint
from src.models import build_model
from src.yolo_pipeline import predict_yolo, process_video_yolo


st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🛰️",
    layout="wide",
)


def _discover_checkpoints() -> Dict[str, Path]:
    """Return available trained classification checkpoints in models/."""
    found: Dict[str, Path] = {}
    for name in SUPPORTED_MODELS:
        path = MODELS_DIR / f"{name}_best.pth"
        if path.exists():
            found[name] = path
    return found


def _get_default_model(checkpoints: Dict[str, Path]) -> str:
    best_json = MODELS_DIR / "best_model.json"
    if best_json.exists():
        try:
            data = json.loads(best_json.read_text(encoding="utf-8"))
            if data.get("model_name") in checkpoints:
                return data["model_name"]
        except Exception:
            pass
    return next(iter(checkpoints))


@st.cache_resource
def load_classifier(checkpoint_path: str) -> Tuple[torch.nn.Module, str, List[str], torch.device]:
    """Load and cache a classification model from disk."""
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    class_names = ckpt["class_names"]

    model = build_model(model_name=model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, model_name, class_names, device


def predict_image(
    image: Image.Image,
    checkpoint_path: Path,
    with_gradcam: bool = False,
) -> Tuple[str, float, Dict[str, float], Optional[Image.Image]]:
    """Run Bird vs Drone classification (and optional Grad-CAM) on a PIL image."""
    model, model_name, class_names, device = load_classifier(str(checkpoint_path))
    transform = get_transforms(model_name=model_name, is_train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    prob_map = {cls: round(float(p), 4) for cls, p in zip(class_names, probs)}
    pred_idx = int(torch.argmax(torch.tensor(probs)).item())

    cam_image = None
    if with_gradcam:
        cam_image, _ = generate_gradcam(
            model=model,
            model_name=model_name,
            input_tensor=tensor,
            original_image=image,
            target_class=pred_idx,
        )

    return class_names[pred_idx], prob_map[class_names[pred_idx]], prob_map, cam_image


def _handle_drone_alert(
    source_name: str,
    model_used: str,
    drone_conf: float,
    alert_threshold: float,
    drone_count: int = 1,
    notes: str = "",
) -> None:
    if drone_conf >= alert_threshold:
        st.error(
            f"🚨 **DRONE INTRUSION ALERT** — Detected in `{source_name}` "
            f"(confidence: {drone_conf * 100:.1f}%, count: {drone_count})"
        )
        log_intrusion_alert(
            source_name=source_name,
            model_used=model_used,
            confidence=drone_conf,
            drone_count=drone_count,
            notes=notes,
        )


def _extract_images_from_uploads(uploaded_files) -> List[Tuple[str, Image.Image]]:
    """Extract (filename, PIL.Image) pairs from uploaded image files or .zip archives."""
    items: List[Tuple[str, Image.Image]] = []
    for f in uploaded_files:
        if f.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(f.read())) as zf:
                for member in zf.namelist():
                    if Path(member).suffix.lower() in IMAGE_EXTENSIONS and not member.startswith("__MACOSX"):
                        with zf.open(member) as img_file:
                            items.append((Path(member).name, Image.open(img_file).convert("RGB")))
        else:
            items.append((f.name, Image.open(f).convert("RGB")))
    return items


def main() -> None:
    st.title("🛰️ Aerial Object Classification & Detection")
    st.caption(
        "Classify aerial imagery into **Bird** or **Drone** with **Grad-CAM**, "
        "**YOLOv8** image/video detection, **Batch CSV export**, and **Intrusion Alert logging**."
    )

    checkpoints = _discover_checkpoints()
    yolo_weights = MODELS_DIR / "yolov8_best.pt"

    with st.sidebar:
        st.header("Settings")
        mode = st.radio(
            "Task Mode",
            options=["Classification (Bird vs Drone)", "Object Detection (YOLOv8)", "Both"],
            index=0,
        )

        selected_model = None
        if checkpoints:
            default_name = _get_default_model(checkpoints)
            options = list(checkpoints.keys())
            selected_model = st.selectbox(
                "Classification Model",
                options=options,
                index=options.index(default_name),
            )
        else:
            st.warning("No trained classification checkpoints found in `models/`.")

        show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)
        conf_threshold = st.slider("YOLOv8 Confidence Threshold", 0.10, 0.95, 0.25, 0.05)
        alert_threshold = st.slider("Drone Intrusion Alert Threshold", 0.30, 0.99, 0.70, 0.05)

    tab_infer, tab_video, tab_batch, tab_alerts, tab_reports = st.tabs([
        "🔍 Single Image",
        "🎥 Video & Webcam",
        "📦 Batch Inference",
        "🚨 Intrusion Alerts",
        "📊 Reports & Export",
    ])

    # ── Tab 1: Single Image ───────────────────────────────────────────────────
    with tab_infer:
        uploaded = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Uploaded Image")
                st.image(image, use_container_width=True)

            with col2:
                if mode in ("Classification (Bird vs Drone)", "Both"):
                    st.subheader("Classification Result")
                    if selected_model is not None:
                        label, conf, prob_map, cam_img = predict_image(
                            image, checkpoints[selected_model], with_gradcam=show_gradcam
                        )
                        st.metric("Predicted Class", label.upper(), f"{conf * 100:.2f}% confidence")
                        st.bar_chart(prob_map)
                        if cam_img is not None:
                            st.image(cam_img, caption=f"Grad-CAM ({selected_model})", use_container_width=True)
                        if label.lower() == "drone":
                            _handle_drone_alert(uploaded.name, selected_model, conf, alert_threshold)
                    else:
                        st.info("Train a classification model to enable predictions.")

                if mode in ("Object Detection (YOLOv8)", "Both"):
                    st.subheader("YOLOv8 Object Detection")
                    if yolo_weights.exists():
                        det_out = predict_yolo(image, weights_path=yolo_weights, conf=conf_threshold)
                        st.image(det_out["annotated_image"], caption="YOLOv8 Detections", use_container_width=True)
                        if det_out["detections"]:
                            st.dataframe(det_out["detections"], use_container_width=True)
                            drone_dets = [d for d in det_out["detections"] if d["label"].lower() == "drone"]
                            if drone_dets:
                                max_c = max(d["confidence"] for d in drone_dets)
                                _handle_drone_alert(
                                    uploaded.name, "yolov8", max_c, alert_threshold, drone_count=len(drone_dets)
                                )
                        else:
                            st.info("No objects detected above the selected confidence threshold.")
                    else:
                        st.info("YOLOv8 weights (`models/yolov8_best.pt`) not found.")

    # ── Tab 2: Video & Webcam ─────────────────────────────────────────────────
    with tab_video:
        st.subheader("Webcam Snapshot & Video Stream Detection")
        cam_img_file = st.camera_input("Capture from Webcam")
        if cam_img_file is not None:
            cam_pil = Image.open(cam_img_file).convert("RGB")
            if selected_model is not None:
                label, conf, _, gradcam_cam = predict_image(
                    cam_pil, checkpoints[selected_model], with_gradcam=show_gradcam
                )
                st.metric("Webcam Prediction", label.upper(), f"{conf * 100:.2f}%")
                if gradcam_cam is not None:
                    st.image(gradcam_cam, caption="Webcam Grad-CAM", use_container_width=True)
                if label.lower() == "drone":
                    _handle_drone_alert("webcam_snapshot", selected_model, conf, alert_threshold)
            if yolo_weights.exists():
                det_cam = predict_yolo(cam_pil, weights_path=yolo_weights, conf=conf_threshold)
                st.image(det_cam["annotated_image"], caption="Webcam YOLOv8 Detection", use_container_width=True)

        st.divider()
        video_file = st.file_uploader("Upload an aerial video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        if video_file is not None:
            if not yolo_weights.exists():
                st.warning("Train YOLOv8 (`models/yolov8_best.pt`) to run video object detection.")
            elif st.button("Run YOLOv8 Video Detection"):
                with st.spinner("Processing video frames..."):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        in_path = Path(tmpdir) / video_file.name
                        out_path = Path(tmpdir) / f"annotated_{video_file.name}"
                        in_path.write_bytes(video_file.read())
                        vid_stats = process_video_yolo(
                            video_path=in_path,
                            output_path=out_path,
                            weights_path=yolo_weights,
                            conf=conf_threshold,
                        )
                        st.success(
                            f"Processed {vid_stats['frames_processed']} frames. "
                            f"Detections: {vid_stats['class_counts']}"
                        )
                        if vid_stats["max_drone_confidence"] >= alert_threshold:
                            _handle_drone_alert(
                                video_file.name,
                                "yolov8_video",
                                vid_stats["max_drone_confidence"],
                                alert_threshold,
                                drone_count=vid_stats["class_counts"].get("drone", 1),
                                notes=f"frames={vid_stats['frames_processed']}",
                            )
                        video_bytes = out_path.read_bytes()
                        st.download_button(
                            "Download Annotated Video",
                            data=video_bytes,
                            file_name=f"annotated_{video_file.name}",
                            mime="video/mp4",
                        )

    # ── Tab 3: Batch Inference ────────────────────────────────────────────────
    with tab_batch:
        st.subheader("Batch Image Inference & CSV Export")
        batch_files = st.file_uploader(
            "Upload multiple images or a .zip archive",
            type=["jpg", "jpeg", "png", "webp", "zip"],
            accept_multiple_files=True,
        )
        if batch_files and st.button("Run Batch Inference"):
            if selected_model is None and not yolo_weights.exists():
                st.warning("No classification or YOLOv8 models found in `models/`.")
            else:
                items = _extract_images_from_uploads(batch_files)
                rows = []
                progress = st.progress(0.0)
                for idx, (fname, img) in enumerate(items):
                    row: Dict[str, object] = {"filename": fname}
                    if selected_model is not None:
                        label, conf, _, _ = predict_image(img, checkpoints[selected_model], with_gradcam=False)
                        row["predicted_class"] = label
                        row["confidence"] = conf
                        if label.lower() == "drone" and conf >= alert_threshold:
                            log_intrusion_alert(fname, selected_model, conf, notes="batch_inference")
                    if yolo_weights.exists():
                        det = predict_yolo(img, weights_path=yolo_weights, conf=conf_threshold)
                        row["yolo_total_boxes"] = len(det["detections"])
                        row["yolo_drones"] = sum(1 for d in det["detections"] if d["label"].lower() == "drone")
                        row["yolo_birds"] = sum(1 for d in det["detections"] if d["label"].lower() == "bird")
                    rows.append(row)
                    progress.progress((idx + 1) / max(len(items), 1))

                df_batch = pd.DataFrame(rows)
                st.dataframe(df_batch, use_container_width=True)
                st.download_button(
                    "Download Batch Results CSV",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="batch_inference_results.csv",
                    mime="text/csv",
                )

    # ── Tab 4: Intrusion Alerts ───────────────────────────────────────────────
    with tab_alerts:
        st.subheader("Drone Intrusion Alert Log")
        alerts_df = load_alert_history()
        if alerts_df.empty:
            st.info("No drone intrusion alerts recorded yet.")
        else:
            st.dataframe(alerts_df, use_container_width=True)
            col_dl, col_clr = st.columns(2)
            with col_dl:
                st.download_button(
                    "Download Alerts CSV",
                    data=alerts_df.to_csv(index=False).encode("utf-8"),
                    file_name="intrusion_alerts.csv",
                    mime="text/csv",
                )
            with col_clr:
                if st.button("Clear Alert History"):
                    clear_alert_history()
                    st.rerun()

    # ── Tab 5: Reports & Export ───────────────────────────────────────────────
    with tab_reports:
        report_md = REPORTS_DIR / "model_comparison_report.md"
        if report_md.exists():
            st.markdown(report_md.read_text(encoding="utf-8"))
        else:
            st.info("No comparison report found yet. Run `python -m src.evaluate` after training models.")

        comp_chart = REPORTS_DIR / "model_comparison.png"
        if comp_chart.exists():
            st.image(str(comp_chart), caption="Model Comparison", use_container_width=True)

        st.divider()
        st.subheader("Edge Deployment Export (TorchScript / ONNX)")
        if checkpoints:
            export_target = st.selectbox("Select Model to Export", options=list(checkpoints.keys()), key="export_sel")
            export_fmt = st.radio("Export Format", options=["torchscript", "onnx", "both"], horizontal=True)
            if st.button("Export & Benchmark Model"):
                with st.spinner("Exporting and benchmarking..."):
                    res = export_checkpoint(checkpoints[export_target], export_format=export_fmt)
                    st.json(res)
        else:
            st.info("Train a classification model first to export it.")


if __name__ == "__main__":
    main()
