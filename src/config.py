"""Central configuration for Aerial Object Classification & Detection."""

from pathlib import Path
import torch

# Root directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CLASSIFICATION_DATA_DIR = DATA_DIR / "classification_dataset"
DETECTION_DATA_DIR = DATA_DIR / "object_detection_Dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ensure output directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Classification settings
CLASS_NAMES = ["bird", "drone"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
EARLY_STOPPING_PATIENCE = 5
RANDOM_SEED = 42

# ImageNet normalization constants for pretrained backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SUPPORTED_MODELS = ["custom_cnn", "resnet50", "mobilenet_v2", "efficientnet_b0"]


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
