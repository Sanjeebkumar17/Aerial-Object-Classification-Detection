"""Custom CNN and Transfer Learning model architectures."""

import torch
import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES, SUPPORTED_MODELS


class CustomCNN(nn.Module):
    """Custom Convolutional Neural Network for Bird vs Drone classification.

    Architecture: 4 Conv-BatchNorm-ReLU-MaxPool blocks, Dropout, AdaptiveAvgPool,
    and a two-layer dense classification head.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_transfer_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    fine_tune: bool = False,
) -> nn.Module:
    """Load a pretrained torchvision backbone and replace its classification head."""
    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        if not fine_tune:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        if not fine_tune:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if not fine_tune:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported transfer model: {model_name}")


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    fine_tune: bool = False,
) -> nn.Module:
    """Factory function returning CustomCNN or a Transfer Learning model."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {SUPPORTED_MODELS}.")
    if model_name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    return build_transfer_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        fine_tune=fine_tune,
    )
