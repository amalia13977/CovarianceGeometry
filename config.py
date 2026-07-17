"""
config.py
─────────
Central place for everything that used to be hardcoded to DermaMNIST in the
original notebook. Add a new MedMNIST dataset by adding one line to
MEDMNIST_REGISTRY — nothing else in the app needs to change.
"""

from medmnist import (
    BloodMNIST,
    DermaMNIST,
    PathMNIST,
    TissueMNIST,
    BreastMNIST,
    OrganAMNIST,
    OrganCMNIST,
    OrganSMNIST,
    PneumoniaMNIST,
    RetinaMNIST,
    ChestMNIST,
    OCTMNIST,
)

# ── Dataset registry ────────────────────────────────────────────────
# Every MedMNIST dataset the sidebar dropdown can offer.
MEDMNIST_REGISTRY = {
    "BloodMNIST": BloodMNIST,
    "DermaMNIST": DermaMNIST,
    "PathMNIST": PathMNIST,
    "TissueMNIST": TissueMNIST,
    "BreastMNIST": BreastMNIST,
    "OrganAMNIST": OrganAMNIST,
    "OrganCMNIST": OrganCMNIST,
    "OrganSMNIST": OrganSMNIST,
    "PneumoniaMNIST": PneumoniaMNIST,
    "RetinaMNIST": RetinaMNIST,
    "ChestMNIST": ChestMNIST,
    "OCTMNIST": OCTMNIST,
}

DATASET_NAMES = list(MEDMNIST_REGISTRY.keys())

# Datasets whose labels are multi-label (multi-hot) rather than a single
# integer class id. ChestMNIST is the only one in this registry. We fold
# these down to a single "primary" label (see dataset.get_scalar_labels)
# so the rest of the pipeline never has to special-case them, but it's
# worth flagging in the UI since the even/odd split is then an
# approximation of the original multi-label task.
MULTI_LABEL_DATASETS = {"ChestMNIST"}

# ── Fixed pipeline constants ────────────────────────────────────────
IMAGE_SIZE = 224
DINOV2_MODEL_NAME = "dinov2_vits14"
DINOV2_FEATURE_DIM = 384          # patch-token dim of dinov2_vits14
FEATURE_MAP_HW = 16               # 224 / 14 patch size -> 16x16 tokens

# ── Default experiment settings (all editable from the sidebar) ─────
DEFAULT_CONFIG = {
    "epochs": 30,
    "batch_size": 32,          # feature-level training batch size
    "extract_batch_size": 8,   # image-level batch size for DINOv2 extraction
    "lr": 1e-3,
    "reduced_dim": 64,         # "Covariance Dimension" in the sidebar
    "seed": 42,
    "threshold": 0.5,          # unknown-score threshold (1 - softmax confidence)
    "lambda_shrink": 0.2,      # SPD shrinkage regularisation
}

MIN_REDUCED_DIM = 8
MAX_REDUCED_DIM = 128
