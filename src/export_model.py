"""Export trained PyTorch models to TorchScript / ONNX and benchmark inference latency."""

import argparse
from pathlib import Path
import time
from typing import Any, Dict

import torch

from src.config import IMAGE_SIZE, MODELS_DIR, get_device
from src.models import build_model


def benchmark_model(
    model: torch.nn.Module,
    device: torch.device,
    runs: int = 30,
    warmup: int = 5,
) -> Dict[str, float]:
    """Measure average single-image inference latency (ms) and throughput (FPS)."""
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    avg_ms = (elapsed / max(runs, 1)) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return {"latency_ms": round(avg_ms, 2), "fps": round(fps, 1)}


def export_checkpoint(
    checkpoint_path: Path,
    export_format: str = "torchscript",
    output_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Export a saved .pth checkpoint to TorchScript (.pt) and/or ONNX (.onnx)."""
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    class_names = ckpt["class_names"]

    model = build_model(model_name=model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    exported: Dict[str, Any] = {"model_name": model_name, "artifacts": {}}

    if export_format in ("torchscript", "both"):
        ts_path = output_dir / f"{model_name}_scripted.pt"
        traced = torch.jit.trace(model, dummy)
        traced.save(str(ts_path))
        exported["artifacts"]["torchscript"] = str(ts_path)

    if export_format in ("onnx", "both"):
        onnx_path = output_dir / f"{model_name}.onnx"
        try:
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
                opset_version=17,
            )
            exported["artifacts"]["onnx"] = str(onnx_path)
        except Exception as exc:
            exported["onnx_error"] = str(exc)

    exported["cpu_benchmark"] = benchmark_model(model, device=device, runs=20, warmup=3)
    if torch.cuda.is_available():
        gpu_model = model.to(get_device())
        exported["gpu_benchmark"] = benchmark_model(gpu_model, device=get_device(), runs=30, warmup=5)

    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained model to TorchScript/ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--format", type=str, default="torchscript", choices=["torchscript", "onnx", "both"])
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    result = export_checkpoint(args.checkpoint, export_format=args.format, output_dir=args.output_dir)
    print(result)
