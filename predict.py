"""
predict.py
──────────
Inference for both app modes described in the deployment brief:
  1. Upload Image  — an arbitrary PNG/JPEG/JPG from the user
  2. Random Test Sample — a sample pulled directly from the loaded
     MedMNIST test set, for quick demoing without needing to prepare
     images.

Both funnel through the same pipeline used during training:
    image -> DINOv2 features -> projection+GroupNorm -> Covariance
    Pooling -> Log-Euclidean Mapping -> LayerNorm -> L2-normalise
    -> ETF classifier -> softmax confidence -> Known/Unknown decision
"""

import random

import numpy as np
import torch

from utils import pil_to_model_input, array_to_pil, softmax_confidence


@torch.no_grad()
def predict_from_tensor(model, image_tensor: torch.Tensor, backbone,
                         known_classes, threshold: float, device: str = "cuda"):
    """Run the full pipeline on a single (1, 3, H, W) image tensor.

    Returns a dict with everything the "Upload Image" / "Random Test
    Sample" panels need to display.
    """
    model.eval()
    imgs = image_tensor.to(device)
    imgs = imgs.half() if device == "cuda" else imgs.float()

    tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
    B, N, D = tokens.shape
    H = W = int(N ** 0.5)
    feat_map = tokens.permute(0, 2, 1).reshape(B, D, H, W).float()

    logits = model(feat_map.to(device))
    pred_idx, confidence, unknown_score = softmax_confidence(logits)

    pred_idx = int(pred_idx.item())
    confidence = float(confidence.item())
    unknown_score = float(unknown_score.item())
    predicted_class = known_classes[pred_idx]

    is_unknown = unknown_score >= threshold

    return {
        "feature_map": feat_map,           # for the Feature Visualization panel
        "predicted_class": predicted_class,
        "confidence": confidence,
        "distance_score": unknown_score,
        "is_unknown": is_unknown,
        "decision": "Unknown" if is_unknown else "Known",
        "threshold_used": threshold,
    }


@torch.no_grad()
def predict_uploaded_image(model, pil_image, backbone, known_classes,
                            threshold: float, image_size: int = 224, device: str = "cuda"):
    image_tensor = pil_to_model_input(pil_image, image_size=image_size)
    return predict_from_tensor(model, image_tensor, backbone, known_classes, threshold, device)


def sample_random_test_image(test_data, seed: int = None):
    """Pick a random raw sample straight from the (already-loaded)
    MedMNIST test split. Returns (pil_image, true_label:int).
    """
    rng = random.Random(seed)
    idx = rng.randrange(len(test_data))
    img, target = test_data[idx]
    label_arr = np.asarray(target).reshape(-1)
    true_label = int(label_arr[0]) if label_arr.size == 1 else int(np.nonzero(label_arr)[0][0]) if np.any(label_arr) else 0
    pil_image = img if hasattr(img, "convert") else array_to_pil(np.asarray(img))
    return pil_image, true_label, idx
