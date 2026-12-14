"""Steps 6 & 7: Model evaluation, confusion matrix, classification report, and comparison."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from src.config import (
    BATCH_SIZE,
    CLASSIFICATION_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SUPPORTED_MODELS,
    get_device,
)
from src.data_utils import create_dataloaders
from src.export_model import benchmark_model
from src.models import build_model


def plot_confusion_matrix(cm, class_names: List[str], model_name: str, output_path: Path) -> None:
    """Save a heatmap of the confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in class_names],
        yticklabels=[c.capitalize() for c in class_names],
        ax=ax,
    )
    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path = CLASSIFICATION_DATA_DIR,
    batch_size: int = BATCH_SIZE,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    """Evaluate a saved classification checkpoint on the test (or valid) set."""
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    class_names = checkpoint["class_names"]

    _, val_loader, test_loader, _ = create_dataloaders(
        data_dir=data_dir, model_name=model_name, batch_size=batch_size
    )
    eval_loader = test_loader if test_loader is not None else val_loader
    split_used = "test" if test_loader is not None else "valid"

    model = build_model(model_name=model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, targets in eval_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(targets.tolist())
            y_pred.extend(preds.cpu().tolist())

    cm = confusion_matrix(y_true, y_pred)
    report_str = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, class_names, model_name, reports_dir / f"{model_name}_confusion_matrix.png")

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Load training time & val accuracy from history if available
    history_path = reports_dir / f"{model_name}_history.json"
    training_time_sec = None
    best_val_acc = checkpoint.get("best_val_acc")
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            hist_data = json.load(f)
            training_time_sec = hist_data.get("training_time_sec")
            best_val_acc = hist_data.get("best_val_acc", best_val_acc)

    gen_gap = round(abs(float(best_val_acc) - acc), 4) if best_val_acc is not None else None
    bench = benchmark_model(model, device=device, runs=20, warmup=3)

    print(f"\n=== Evaluation: {model_name} ({split_used} set) ===")
    print(report_str)

    return {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "split_evaluated": split_used,
        "test_accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "best_val_acc": round(float(best_val_acc), 4) if best_val_acc is not None else None,
        "generalization_gap": gen_gap,
        "training_time_sec": training_time_sec,
        "latency_ms": bench["latency_ms"],
        "fps": bench["fps"],
        "classification_report": report_str,
    }


def plot_model_comparison(results: List[Dict[str, Any]], output_path: Path) -> None:
    """Create a grouped bar chart comparing Accuracy and F1-score across models."""
    names = [r["model_name"] for r in results]
    accs = [r["test_accuracy"] for r in results]
    f1s = [r["f1_score"] for r in results]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar([p - width / 2 for p in x], accs, width, label="Accuracy")
    b2 = ax.bar([p + width / 2 for p in x], f1s, width, label="F1-Score")
    ax.bar_label(b1, fmt="%.3f", padding=3)
    ax.bar_label(b2, fmt="%.3f", padding=3)

    ax.set_ylim(0, 1.12)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison (Test Accuracy & F1-Score)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def compare_models(
    data_dir: Path = CLASSIFICATION_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> List[Dict[str, Any]]:
    """Evaluate all available checkpoints, rank them, and save comparison reports."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = [models_dir / f"{m}_best.pth" for m in SUPPORTED_MODELS if (models_dir / f"{m}_best.pth").exists()]
    if not checkpoints:
        raise FileNotFoundError(f"No trained checkpoints found in {models_dir}.")

    results = [evaluate_checkpoint(cp, data_dir=data_dir, reports_dir=reports_dir) for cp in checkpoints]
    results.sort(key=lambda r: (r["f1_score"], r["test_accuracy"]), reverse=True)

    plot_model_comparison(results, reports_dir / "model_comparison.png")

    with open(reports_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save best model pointer for Streamlit
    best = results[0]
    with open(models_dir / "best_model.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best["model_name"],
                "checkpoint_path": best["checkpoint_path"],
                "test_accuracy": best["test_accuracy"],
                "f1_score": best["f1_score"],
            },
            f,
            indent=2,
        )

    # Generate Markdown comparison report
    lines = [
        "# Model Comparison Report\n",
        f"**Best Performing Model:** `{best['model_name']}` "
        f"(Test Accuracy: **{best['test_accuracy']:.4f}**, F1-Score: **{best['f1_score']:.4f}**)\n",
        "\n| Model | Test Accuracy | Precision | Recall | F1-Score | Best Val Acc | Gen. Gap | Train Time (s) | Latency (ms) | FPS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        val_acc = f"{r['best_val_acc']:.4f}" if r["best_val_acc"] is not None else "N/A"
        gap = f"{r['generalization_gap']:.4f}" if r["generalization_gap"] is not None else "N/A"
        t_sec = f"{r['training_time_sec']:.2f}" if r["training_time_sec"] is not None else "N/A"
        lat = f"{r['latency_ms']:.2f}" if r.get("latency_ms") is not None else "N/A"
        fps = f"{r['fps']:.1f}" if r.get("fps") is not None else "N/A"
        lines.append(
            f"| `{r['model_name']}` | {r['test_accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {val_acc} | {gap} | {t_sec} | {lat} | {fps} |"
        )

    lines.append("\n## Detailed Classification Reports\n")
    for r in results:
        lines.append(f"### `{r['model_name']}`\n```text\n{r['classification_report']}```\n")

    report_md = "\n".join(lines)
    with open(reports_dir / "model_comparison_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"\nSaved comparison report to {reports_dir / 'model_comparison_report.md'}")
    print(f"Best model saved to {models_dir / 'best_model.json'}: {best['model_name']}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and compare trained aerial classifiers.")
    parser.add_argument("--data-dir", type=Path, default=CLASSIFICATION_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    compare_models(data_dir=args.data_dir, models_dir=args.models_dir, reports_dir=args.reports_dir)
