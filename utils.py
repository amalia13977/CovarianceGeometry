"""
utils.py
────────
Small, dependency-light helpers shared across modules. Deliberately kept
free of any `streamlit` import so it can be reused/tested outside the app
(e.g. from the original Colab notebook, or a unit test).
"""

import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

IMAGE_NORM_MEAN = [0.5, 0.5, 0.5]
IMAGE_NORM_STD = [0.5, 0.5, 0.5]


def set_seed(seed: int = 42) -> None:
    """Seed python/numpy/torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_image_transform(image_size: int = 224):
    """Resize + normalise a PIL image for the frozen DINOv2 backbone."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGE_NORM_MEAN, std=IMAGE_NORM_STD),
    ])


def pil_to_model_input(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Convert an arbitrary uploaded PIL image into a (1, 3, H, W) tensor
    ready for the DINOv2 backbone."""
    image = image.convert("RGB")
    transform = build_image_transform(image_size)
    return transform(image).unsqueeze(0)


def array_to_pil(img_array: np.ndarray) -> Image.Image:
    """MedMNIST stores images as uint8 numpy arrays; convert for display."""
    if img_array.ndim == 2:
        return Image.fromarray(img_array).convert("RGB")
    return Image.fromarray(img_array)


def softmax_confidence(logits: torch.Tensor):
    """Return (predicted_class_idx, confidence, unknown_score) per row.
    unknown_score = 1 - max softmax probability (higher => more "unknown").
    """
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    unknown_score = 1 - conf
    return pred, conf, unknown_score


def matrix_to_display(mat: torch.Tensor, max_dim: int = 32) -> np.ndarray:
    """Downsample a (C, C) matrix for heatmap display if it's large, so the
    Feature Visualization panel stays readable for big covariance dims."""
    mat = mat.detach().cpu().numpy()
    if mat.shape[0] <= max_dim:
        return mat
    idx = np.linspace(0, mat.shape[0] - 1, max_dim).astype(int)
    return mat[np.ix_(idx, idx)]
