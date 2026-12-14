"""End-to-end smoke tests for Aerial Object Classification & Detection."""

import json
from pathlib import Path

from PIL import Image
import torch
import yaml

from src.alerts import clear_alert_history, load_alert_history, log_intrusion_alert
from src.data_utils import create_demo_classification_dataset, inspect_classification_dataset
from src.eda import run_eda
from src.evaluate import compare_models
from src.explainability import generate_gradcam
from src.export_model import export_checkpoint
from src.models import build_model
from src.train_classifier import train_model
from src.yolo_pipeline import create_data_yaml


def test_models_forward_pass_and_gradcam():
    x = torch.randn(1, 3, 224, 224)
    img = Image.new("RGB", (224, 224), color=(120, 160, 200))
    for name in ("custom_cnn", "resnet50", "mobilenet_v2", "efficientnet_b0"):
        model = build_model(name, num_classes=2, pretrained=False, fine_tune=False)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 2), f"Unexpected output shape for {name}: {out.shape}"

        overlay, cls_idx = generate_gradcam(model, name, x, img)
        assert overlay.size == (224, 224)
        assert cls_idx in (0, 1)


def test_end_to_end_classification_export_and_compare(tmp_path: Path):
    data_dir = tmp_path / "classification_dataset"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    create_demo_classification_dataset(data_dir, counts_per_split={"train": 8, "valid": 4, "test": 4})
    summary = inspect_classification_dataset(data_dir)
    assert summary["train"] == {"bird": 8, "drone": 8}

    run_eda(data_dir=data_dir, reports_dir=reports_dir)
    assert (reports_dir / "eda_class_distribution.png").exists()
    assert (reports_dir / "eda_sample_images.png").exists()

    for model_name in ("custom_cnn", "mobilenet_v2"):
        ckpt_path, train_summary = train_model(
            model_name=model_name,
            data_dir=data_dir,
            epochs=2,
            batch_size=4,
            pretrained=False,
            use_class_weights=True,
            use_amp=True,
            models_dir=models_dir,
            reports_dir=reports_dir,
        )
        assert ckpt_path.exists()
        assert (reports_dir / f"{model_name}_training_curves.png").exists()
        assert train_summary["epochs_trained"] <= 2

    export_res = export_checkpoint(
        models_dir / "custom_cnn_best.pth",
        export_format="torchscript",
        output_dir=models_dir,
    )
    assert Path(export_res["artifacts"]["torchscript"]).exists()
    assert export_res["cpu_benchmark"]["fps"] > 0

    results = compare_models(data_dir=data_dir, models_dir=models_dir, reports_dir=reports_dir)
    assert len(results) == 2
    assert results[0]["latency_ms"] > 0
    assert results[0]["fps"] > 0
    assert (reports_dir / "model_comparison_report.md").exists()
    assert (reports_dir / "model_comparison.png").exists()
    assert (models_dir / "best_model.json").exists()

    best_info = json.loads((models_dir / "best_model.json").read_text(encoding="utf-8"))
    assert best_info["model_name"] in {"custom_cnn", "mobilenet_v2"}


def test_intrusion_alerts_logging(tmp_path: Path):
    db_path = tmp_path / "alerts.db"
    csv_path = tmp_path / "alerts.csv"

    entry = log_intrusion_alert(
        source_name="sector_7.jpg",
        model_used="resnet50",
        confidence=0.94,
        drone_count=2,
        notes="restricted_zone",
        db_path=db_path,
        csv_path=csv_path,
    )
    assert entry["confidence"] == 0.94
    assert csv_path.exists()

    df = load_alert_history(db_path=db_path)
    assert len(df) == 1
    assert df.iloc[0]["source_name"] == "sector_7.jpg"

    clear_alert_history(db_path=db_path, csv_path=csv_path)
    assert not csv_path.exists()
    assert load_alert_history(db_path=db_path).empty


def test_yolo_data_yaml_generation(tmp_path: Path):
    det_dir = tmp_path / "object_detection_Dataset"
    yaml_path = create_data_yaml(data_dir=det_dir)
    assert yaml_path.exists()
    parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert parsed["nc"] == 2
    assert parsed["names"] == ["bird", "drone"]
