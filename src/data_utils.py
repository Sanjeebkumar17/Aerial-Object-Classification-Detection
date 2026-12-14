"""Dataset inspection, preprocessing, augmentation, and DataLoader utilities."""

from pathlib import Path
from typing import Dict, Optional, Tuple
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inspect_classification_dataset(data_dir: Path) -> Dict[str, Dict[str, int]]:
    """Inspect train/valid/test folder structure and count images per class."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Classification dataset directory not found: {data_dir}")

    summary: Dict[str, Dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        split_counts: Dict[str, int] = {}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            count = sum(
                1 for f in class_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            split_counts[class_dir.name] = count
        summary[split] = split_counts
    return summary


def compute_class_imbalance(train_counts: Dict[str, int]) -> Dict[str, float]:
    """Compute class proportions and inverse-frequency weights for imbalance handling."""
    total = sum(train_counts.values())
    if total == 0:
        return {}
    num_classes = len(train_counts)
    return {
        cls: round(total / (num_classes * max(count, 1)), 4)
        for cls, count in train_counts.items()
    }


def get_transforms(model_name: str, is_train: bool = True) -> transforms.Compose:
    """Build preprocessing and augmentation transforms for classification.

    - Pixel values are scaled to [0, 1] by ToTensor().
    - Transfer learning models additionally apply ImageNet mean/std normalization.
    - Training transforms apply rotation, flipping, zoom/cropping, and brightness jitter.
    """
    use_imagenet_norm = model_name != "custom_cnn"
    ops = []

    if is_train:
        ops.extend([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ])
    else:
        ops.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))

    ops.append(transforms.ToTensor())
    if use_imagenet_norm:
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return transforms.Compose(ops)


def create_dataloaders(
    data_dir: Path,
    model_name: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], list]:
    """Create PyTorch DataLoaders for train, valid, and optional test splits."""
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    valid_dir = data_dir / "valid"
    test_dir = data_dir / "test"

    if not train_dir.exists() or not valid_dir.exists():
        raise FileNotFoundError(
            f"Expected 'train' and 'valid' directories inside {data_dir}"
        )

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(model_name, is_train=True))
    val_ds = datasets.ImageFolder(valid_dir, transform=get_transforms(model_name, is_train=False))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )

    test_loader = None
    if test_dir.exists():
        test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(model_name, is_train=False))
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available()
        )

    return train_loader, val_loader, test_loader, train_ds.classes


def create_demo_classification_dataset(
    target_dir: Path,
    counts_per_split: Optional[Dict[str, int]] = None,
    seed: int = 42,
) -> Path:
    """Generate a small synthetic Bird vs Drone .jpg dataset for testing/demo."""
    rng = random.Random(seed)
    target_dir = Path(target_dir)
    counts = counts_per_split or {"train": 16, "valid": 8, "test": 6}

    for split, per_class in counts.items():
        for cls in CLASS_NAMES:
            cls_dir = target_dir / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(per_class):
                bg_color = (rng.randint(150, 220), rng.randint(180, 240), rng.randint(210, 255))
                img = Image.new("RGB", (256, 256), bg_color)
                draw = ImageDraw.Draw(img)
                cx, cy = rng.randint(80, 176), rng.randint(80, 176)
                if cls == "bird":
                    # Simple V-wing silhouette
                    draw.arc([cx - 40, cy - 20, cx, cy + 20], 180, 360, fill=(30, 30, 30), width=4)
                    draw.arc([cx, cy - 20, cx + 40, cy + 20], 180, 360, fill=(30, 30, 30), width=4)
                else:
                    # Simple quadcopter cross + rotors
                    draw.line([cx - 30, cy - 30, cx + 30, cy + 30], fill=(40, 40, 40), width=4)
                    draw.line([cx - 30, cy + 30, cx + 30, cy - 30], fill=(40, 40, 40), width=4)
                    for dx, dy in [(-30, -30), (30, -30), (-30, 30), (30, 30)]:
                        draw.ellipse([cx + dx - 10, cy + dy - 10, cx + dx + 10, cy + dy + 10], outline=(200, 30, 30), width=3)
                img.save(cls_dir / f"{cls}_{idx:03d}.jpg", quality=90)

    return target_dir
