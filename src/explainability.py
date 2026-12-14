"""Grad-CAM explainability heatmap generator for aerial classification models."""

from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn


def get_target_conv_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final convolutional layer for Grad-CAM based on architecture."""
    if model_name == "custom_cnn":
        # Last Conv2d block inside features[-1][0]
        return model.features[-1][0]
    if model_name == "resnet50":
        return model.layer4[-1].conv3
    if model_name in ("mobilenet_v2", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(f"Grad-CAM not configured for model '{model_name}'.")


def generate_gradcam(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: Optional[int] = None,
    alpha: float = 0.45,
) -> Tuple[Image.Image, int]:
    """Compute a Grad-CAM heatmap overlay on the original PIL image.

    Returns (overlay_pil_image, target_class_index).
    """
    target_layer = get_target_conv_layer(model, model_name)
    activations = []
    gradients = []

    def forward_hook(_module, _inp, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)
    model.eval()

    try:
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())
            score = logits[0, target_class]
            model.zero_grad()
            score.backward()
    finally:
        handle.remove()

    if not activations or not gradients:
        return original_image.convert("RGB"), int(target_class or 0)

    act = activations[0].detach().squeeze(0)  # [C, H, W]
    grad = gradients[0].detach().squeeze(0)   # [C, H, W]
    weights = grad.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min())

    rgb = np.array(original_image.convert("RGB"))
    h, w = rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = np.uint8((1.0 - alpha) * rgb + alpha * heatmap)
    return Image.fromarray(overlay), int(target_class)
