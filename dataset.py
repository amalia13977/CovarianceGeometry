"""
dataset.py
──────────
Everything dataset-related: loading any MedMNIST dataset by name,
computing the Known (even labels) / Unknown (odd labels) split
automatically for however many classes that dataset has, and extracting
frozen DINOv2 features. No dataset name is ever hardcoded — the dropdown
in the sidebar drives all of this.
"""

import os

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

from config import MEDMNIST_REGISTRY, IMAGE_SIZE, DINOV2_MODEL_NAME


# ── Loading raw splits ───────────────────────────────────────────────
def load_raw_splits(dataset_name: str):
    """Download (if needed) and instantiate train/val/test splits for the
    selected MedMNIST dataset."""
    if dataset_name not in MEDMNIST_REGISTRY:
        raise ValueError(f"Unknown MedMNIST dataset: {dataset_name}")
    dataset_class = MEDMNIST_REGISTRY[dataset_name]
    train_data = dataset_class(split="train", download=True, size=IMAGE_SIZE, as_rgb=True)
    val_data = dataset_class(split="val", download=True, size=IMAGE_SIZE, as_rgb=True)
    test_data = dataset_class(split="test", download=True, size=IMAGE_SIZE, as_rgb=True)
    return train_data, val_data, test_data


# ── Label handling (single-label AND multi-label datasets) ───────────
def get_scalar_labels(labels_array: np.ndarray) -> np.ndarray:
    """Collapse MedMNIST labels into one integer class id per sample.

    Almost every MedMNIST task is single-label and already stores an
    (N, 1) integer array. ChestMNIST is multi-label (N, 14) multi-hot;
    for that dataset we fall back to the index of the first active
    finding (0 if none), so the rest of the app can treat every dataset
    uniformly with a plain even/odd split.
    """
    labels_array = np.asarray(labels_array)
    if labels_array.ndim == 1:
        return labels_array.astype(int)
    if labels_array.shape[1] == 1:
        return labels_array[:, 0].astype(int)

    # Multi-label -> first active column, else 0
    scalar = np.zeros(labels_array.shape[0], dtype=int)
    nonzero_rows, nonzero_cols = np.nonzero(labels_array)
    seen = set()
    for r, c in zip(nonzero_rows, nonzero_cols):
        if r not in seen:
            scalar[r] = c
            seen.add(r)
    return scalar


def compute_known_unknown_split(train_data):
    """Known = all EVEN labels, Unknown = all ODD labels. Adapts
    automatically to however many classes the dataset has — no
    hardcoded class list.
    """
    num_classes = len(train_data.info["label"])
    task = train_data.info.get("task", "")
    all_classes = list(range(num_classes))
    known_classes = [c for c in all_classes if c % 2 == 0]
    unknown_classes = [c for c in all_classes if c % 2 == 1]
    return known_classes, unknown_classes, num_classes, task


# ── Transform / DataLoaders ───────────────────────────────────────────
def build_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def make_collate_fn(transform):
    def collate_fn(batch):
        images, targets = zip(*batch)
        images = torch.stack([transform(img) for img in images])
        labels_arr = get_scalar_labels(np.stack([np.asarray(t) for t in targets]))
        labels = torch.tensor(labels_arr, dtype=torch.long)
        return images, labels
    return collate_fn


def build_loaders(train_data, val_data, test_data, known_classes, batch_size: int = 8):
    """Known-classes-only train/val loaders, and a full (known + unknown)
    test loader, for the currently selected dataset."""
    transform = build_transform()
    collate_fn = make_collate_fn(transform)

    train_labels_all = get_scalar_labels(train_data.labels)
    val_labels_all = get_scalar_labels(val_data.labels)

    train_indices = np.where(np.isin(train_labels_all, known_classes))[0].tolist()
    val_indices = np.where(np.isin(val_labels_all, known_classes))[0].tolist()
    test_indices = list(range(len(test_data)))

    train_subset = Subset(train_data, train_indices)
    val_subset = Subset(val_data, val_indices)
    test_subset = Subset(test_data, test_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, train_indices, val_indices, test_indices


# ── DINOv2 frozen feature extraction ─────────────────────────────────
_dinov2_cache = {}


def load_dinov2_backbone(device: str = "cuda"):
    """Load (and cache in-process) the frozen DINOv2-ViT-S/14 backbone."""
    key = (DINOV2_MODEL_NAME, device)
    if key in _dinov2_cache:
        return _dinov2_cache[key]

    backbone = torch.hub.load("facebookresearch/dinov2", DINOV2_MODEL_NAME)
    backbone = backbone.to(device).eval()
    if device == "cuda":
        backbone = backbone.half()
    _dinov2_cache[key] = backbone
    return backbone


@torch.no_grad()
def extract_features(loader, backbone, device: str = "cuda", desc: str = "Extracting", progress_cb=None):
    """Stream a DataLoader of images through frozen DINOv2, returning
    (feats, labels) as CPU tensors. feats is (N, 384, 16, 16).

    progress_cb(step, total), if given, is called after every batch so
    the Streamlit UI can show a progress bar without touching this
    module's internals.
    """
    all_feats, all_labels = [], []
    total = len(loader)
    for i, (imgs, lbls) in enumerate(tqdm(loader, desc=desc)):
        imgs = imgs.to(device)
        imgs = imgs.half() if device == "cuda" else imgs.float()

        tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]  # (B, N, D)
        B, N, D = tokens.shape
        H = W = int(N ** 0.5)
        feat_map = tokens.permute(0, 2, 1).reshape(B, D, H, W).float().cpu()

        all_feats.append(feat_map)
        all_labels.append(lbls)

        del imgs, tokens, feat_map
        if device == "cuda":
            torch.cuda.empty_cache()

        if progress_cb is not None:
            progress_cb(i + 1, total)

    feats = torch.cat(all_feats, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return feats, labels


def remap_to_known_indices(feats, labels, known_classes):
    """Filter to known classes only and remap labels to 0..K-1 (the
    contiguous label space the classifier is trained on)."""
    class_to_idx = {orig: new for new, orig in enumerate(known_classes)}
    mask = torch.isin(labels, torch.tensor(known_classes))
    feats_known = feats[mask]
    labels_orig = labels[mask]
    labels_mapped = torch.tensor([class_to_idx[l.item()] for l in labels_orig], dtype=torch.long)
    return feats_known, labels_mapped
