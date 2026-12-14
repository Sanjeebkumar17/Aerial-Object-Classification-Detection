"""Optional YOLOv8 Object Detection pipeline for Bird & Drone localization."""

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import yaml

from src.config import CLASS_NAMES, DETECTION_DATA_DIR, MODELS_DIR, PROJECT_ROOT

# Keep Ultralytics config inside project workspace to avoid global permission issues
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".yolo_config"))


def create_data_yaml(
    data_dir: Path = DETECTION_DATA_DIR,
    output_path: Optional[Path] = None,
    class_names: Optional[List[str]] = None,
) -> Path:
    """Generate a YOLOv8 data.yaml configuration file."""
    data_dir = Path(data_dir).resolve()
    names = class_names or CLASS_NAMES
    yaml_path = Path(output_path) if output_path else data_dir / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    config = {
        "path": str(data_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created YOLOv8 config at {yaml_path}")
    return yaml_path


def train_yolo(
    data_dir: Path = DETECTION_DATA_DIR,
    base_weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    project_dir: Path = PROJECT_ROOT / "runs" / "detect",
) -> Path:
    """Train a YOLOv8 model on the aerial object detection dataset."""
    from ultralytics import YOLO

    yaml_path = create_data_yaml(data_dir=data_dir)
    model = YOLO(base_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project_dir),
        name="aerial_yolov8",
        exist_ok=True,
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    target_weights = MODELS_DIR / "yolov8_best.pt"
    if best_weights.exists():
        target_weights.write_bytes(best_weights.read_bytes())
        print(f"Copied best YOLOv8 weights to {target_weights}")
    return target_weights


def validate_yolo(
    weights_path: Path = MODELS_DIR / "yolov8_best.pt",
    data_dir: Path = DETECTION_DATA_DIR,
) -> Any:
    """Validate a trained YOLOv8 model."""
    from ultralytics import YOLO

    yaml_path = create_data_yaml(data_dir=data_dir)
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(yaml_path))
    print(f"mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")
    return metrics


def predict_yolo(
    source: Any,
    weights_path: Path = MODELS_DIR / "yolov8_best.pt",
    conf: float = 0.25,
) -> Dict[str, Any]:
    """Run YOLOv8 inference on an image (path, PIL Image, or numpy array)."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    results = model.predict(source=source, conf=conf, verbose=False)
    result = results[0]

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "class_id": cls_id,
            "label": result.names.get(cls_id, str(cls_id)),
            "confidence": round(float(box.conf[0]), 4),
            "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
        })

    # Annotated BGR numpy array converted to RGB for display
    annotated_rgb = result.plot()[:, :, ::-1]
    return {"detections": detections, "annotated_image": annotated_rgb}


def process_video_yolo(
    video_path: Path,
    output_path: Path,
    weights_path: Path = MODELS_DIR / "yolov8_best.pt",
    conf: float = 0.25,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Run YOLOv8 detection frame-by-frame on a video file and write annotated output."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    model = YOLO(str(weights_path))
    frame_count = 0
    class_counts: Dict[str, int] = {}
    max_drone_conf = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            results = model.predict(source=frame, conf=conf, verbose=False)
            res = results[0]
            for box in res.boxes:
                cls_id = int(box.cls[0])
                label = res.names.get(cls_id, str(cls_id))
                c_val = float(box.conf[0])
                class_counts[label] = class_counts.get(label, 0) + 1
                if label.lower() == "drone" and c_val > max_drone_conf:
                    max_drone_conf = c_val

            annotated_bgr = res.plot()
            writer.write(annotated_bgr)
            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    return {
        "output_path": str(output_path),
        "frames_processed": frame_count,
        "class_counts": class_counts,
        "max_drone_confidence": round(max_drone_conf, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 aerial object detection pipeline.")
    parser.add_argument("--mode", type=str, required=True, choices=["yaml", "train", "val", "predict"])
    parser.add_argument("--data-dir", type=Path, default=DETECTION_DATA_DIR)
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--source", type=str, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    if args.mode == "yaml":
        create_data_yaml(args.data_dir)
    elif args.mode == "train":
        train_yolo(args.data_dir, base_weights=args.weights, epochs=args.epochs)
    elif args.mode == "val":
        w = Path(args.weights) if args.weights != "yolov8n.pt" else MODELS_DIR / "yolov8_best.pt"
        validate_yolo(weights_path=w, data_dir=args.data_dir)
    elif args.mode == "predict":
        if not args.source:
            raise ValueError("--source is required for predict mode.")
        w = Path(args.weights) if Path(args.weights).exists() else MODELS_DIR / "yolov8_best.pt"
        out = predict_yolo(source=args.source, weights_path=w, conf=args.conf)
        print(f"Detections ({len(out['detections'])}): {out['detections']}")
