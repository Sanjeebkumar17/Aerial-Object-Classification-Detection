"""Training pipeline with EarlyStopping, ModelCheckpoint, and metric tracking."""

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CLASSIFICATION_DATA_DIR,
    EARLY_STOPPING_PATIENCE,
    FINE_TUNE_LR,
    LEARNING_RATE,
    MODELS_DIR,
    NUM_EPOCHS,
    RANDOM_SEED,
    REPORTS_DIR,
    SUPPORTED_MODELS,
    get_device,
)
from src.data_utils import compute_class_imbalance, create_dataloaders, inspect_classification_dataset
from src.models import build_model


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Run one training or evaluation epoch and return loss + classification metrics."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    n_samples = max(len(all_targets), 1)
    return {
        "loss": total_loss / n_samples,
        "accuracy": float(accuracy_score(all_targets, all_preds)),
        "precision": float(precision_score(all_targets, all_preds, average="weighted", zero_division=0)),
        "recall": float(recall_score(all_targets, all_preds, average="weighted", zero_division=0)),
        "f1": float(f1_score(all_targets, all_preds, average="weighted", zero_division=0)),
    }


def plot_training_curves(history: Dict[str, List[float]], model_name: str, output_path: Path) -> None:
    """Plot training and validation accuracy & loss curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", marker="o")
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", marker="s")
    axes[1].set_title(f"{model_name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    model_name: str,
    data_dir: Path = CLASSIFICATION_DATA_DIR,
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: Optional[float] = None,
    fine_tune: bool = False,
    pretrained: bool = True,
    patience: int = EARLY_STOPPING_PATIENCE,
    use_class_weights: bool = True,
    use_amp: Optional[bool] = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Tuple[Path, Dict[str, object]]:
    """Train a classification model with class weights, AMP, EarlyStopping, and ModelCheckpoint."""
    torch.manual_seed(RANDOM_SEED)
    device = get_device()
    amp_enabled = (device.type == "cuda") if use_amp is None else (use_amp and device.type == "cuda")
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, class_names = create_dataloaders(
        data_dir=data_dir, model_name=model_name, batch_size=batch_size
    )

    class_weight_tensor = None
    if use_class_weights:
        summary_counts = inspect_classification_dataset(data_dir).get("train", {})
        if summary_counts:
            weights_map = compute_class_imbalance(summary_counts)
            class_weight_tensor = torch.tensor(
                [weights_map.get(cls, 1.0) for cls in class_names],
                dtype=torch.float32,
                device=device,
            )

    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=pretrained,
        fine_tune=fine_tune,
    ).to(device)

    effective_lr = lr if lr is not None else (FINE_TUNE_LR if fine_tune else LEARNING_RATE)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=effective_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    early_stopping = EarlyStopping(patience=patience)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }

    best_val_acc = -1.0
    checkpoint_path = models_dir / f"{model_name}_best.pth"
    start_time = time.time()

    print(
        f"Training '{model_name}' on {device} (AMP={amp_enabled}, "
        f"class_weights={class_weight_tensor is not None}) for up to {epochs} epochs (lr={effective_lr})..."
    )
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, use_amp=amp_enabled
        )
        val_metrics = _run_epoch(
            model, val_loader, criterion, device, optimizer=None, use_amp=amp_enabled
        )
        scheduler.step(val_metrics["loss"])

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} "
            f"F1: {val_metrics['f1']:.4f}"
        )

        # ModelCheckpoint on best validation accuracy
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(
                {
                    "model_name": model_name,
                    "class_names": class_names,
                    "state_dict": model.state_dict(),
                    "best_val_acc": best_val_acc,
                    "val_f1": val_metrics["f1"],
                },
                checkpoint_path,
            )

        if early_stopping.step(val_metrics["loss"]):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    training_time_sec = round(time.time() - start_time, 2)
    plot_training_curves(history, model_name, reports_dir / f"{model_name}_training_curves.png")

    summary = {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "class_names": class_names,
        "epochs_trained": len(history["train_loss"]),
        "best_val_acc": round(best_val_acc, 4),
        "final_val_f1": round(history["val_f1"][-1], 4),
        "training_time_sec": training_time_sec,
        "history": history,
    }
    with open(reports_dir / f"{model_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Finished '{model_name}' in {training_time_sec}s. Best Val Acc: {best_val_acc:.4f}")
    return checkpoint_path, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train aerial object classification model.")
    parser.add_argument("--model", type=str, default="custom_cnn", choices=SUPPORTED_MODELS)
    parser.add_argument("--data-dir", type=Path, default=CLASSIFICATION_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    train_model(
        model_name=args.model,
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fine_tune=args.fine_tune,
        pretrained=not args.no_pretrained,
        patience=args.patience,
        use_class_weights=not args.no_class_weights,
        use_amp=not args.no_amp,
    )
