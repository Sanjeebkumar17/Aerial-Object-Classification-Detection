"""Step 1: Exploratory Data Analysis (EDA) for the classification dataset."""

import argparse
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.config import CLASSIFICATION_DATA_DIR, REPORTS_DIR
from src.data_utils import (
    IMAGE_EXTENSIONS,
    compute_class_imbalance,
    inspect_classification_dataset,
)


def plot_class_distribution(summary: dict, output_path: Path) -> None:
    """Save a grouped bar chart of image counts per split and class."""
    splits = list(summary.keys())
    classes = sorted({cls for counts in summary.values() for cls in counts})
    x = range(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cls in enumerate(classes):
        values = [summary[s].get(cls, 0) for s in splits]
        offset = (i - (len(classes) - 1) / 2) * width
        bars = ax.bar([pos + offset for pos in x], values, width, label=cls.capitalize())
        ax.bar_label(bars, padding=3)

    ax.set_title("Classification Dataset Distribution by Split & Class")
    ax.set_xticks(list(x))
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel("Number of Images")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_sample_images(data_dir: Path, output_path: Path, samples_per_class: int = 4) -> None:
    """Save a grid of sample training images from each class."""
    train_dir = Path(data_dir) / "train"
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(3 * samples_per_class, 3 * len(classes)))
    if len(classes) == 1:
        axes = [axes]

    for row, cls in enumerate(classes):
        files = [f for f in (train_dir / cls).iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        chosen = random.sample(files, min(samples_per_class, len(files)))
        for col in range(samples_per_class):
            ax = axes[row][col]
            ax.axis("off")
            if col < len(chosen):
                with Image.open(chosen[col]) as img:
                    ax.imshow(img.convert("RGB"))
                ax.set_title(f"{cls.capitalize()} ({chosen[col].name[:12]})")

    plt.suptitle("Sample Training Images", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def run_eda(data_dir: Path, reports_dir: Path = REPORTS_DIR) -> dict:
    """Run dataset inspection and save EDA visualizations."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = inspect_classification_dataset(data_dir)
    print("Dataset Summary:")
    for split, counts in summary.items():
        total = sum(counts.values())
        print(f"  {split.upper()} (total={total}): {counts}")

    if "train" in summary:
        weights = compute_class_imbalance(summary["train"])
        print(f"Computed balanced class weights (train): {weights}")

    plot_class_distribution(summary, reports_dir / "eda_class_distribution.png")
    if (Path(data_dir) / "train").exists():
        plot_sample_images(data_dir, reports_dir / "eda_sample_images.png")
    print(f"Saved EDA plots to {reports_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and visualize aerial classification dataset.")
    parser.add_argument("--data-dir", type=Path, default=CLASSIFICATION_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    run_eda(args.data_dir, args.reports_dir)
