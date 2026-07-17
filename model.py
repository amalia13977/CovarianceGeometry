"""
model.py
────────
Model architectures. Unchanged from the notebook (per the deployment
brief: "keep the existing Covariance Geometry model architecture
unchanged unless necessary for compatibility").

CovarianceETFModel is the model the Streamlit app trains and deploys —
it matches the pipeline described in the brief:

    Input -> Feature Extractor (DINOv2, frozen) -> Covariance Pooling
          -> Log-Euclidean Mapping -> Classifier -> Distance Score
          -> Known / Unknown Decision

VectorBaseline and CovarianceNoLog are kept here too (they were part of
the original ablation study) in case a future version of the app wants
to expose the ablation as an option, but the Streamlit app itself only
trains/deploys CovarianceETFModel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from covariance import CovariancePooling, ETFFixedClassifier


class VectorBaseline(nn.Module):
    """Ablation baseline: global average pooling, no covariance geometry."""

    def __init__(self, in_channels: int = 384, num_classes: int = 6):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, 64, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(8, 64)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.projection(x)
        x = self.gn(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = F.normalize(x, p=2, dim=1)
        return self.classifier(x)


class CovarianceNoLog(nn.Module):
    """Ablation: covariance pooling WITHOUT the Log-Euclidean mapping."""

    def __init__(self, in_channels: int = 384, reduced_dim: int = 64, num_classes: int = 6):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, reduced_dim, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(8, reduced_dim)
        self.flat_dim = reduced_dim * (reduced_dim + 1) // 2
        self.norm = nn.LayerNorm(self.flat_dim)
        self.classifier = ETFFixedClassifier(num_classes, self.flat_dim)

    def forward(self, x):
        B, C_in, H, W = x.shape
        x = self.projection(x)
        x = self.gn(x)

        C = x.shape[1]
        N = H * W
        x = x.view(B, C, N)
        x_centered = x - x.mean(dim=2, keepdim=True)
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / max(N - 1, 1)
        I = torch.eye(C, device=cov.device).unsqueeze(0)
        cov = 0.8 * cov + 0.2 * I

        triu_indices = torch.triu_indices(C, C, offset=0)
        x = cov[:, triu_indices[0], triu_indices[1]]
        x = self.norm(x)
        x = F.normalize(x, p=2, dim=1)
        return self.classifier(x)


class CovarianceETFModel(nn.Module):
    """Full model: Covariance Pooling + Log-Euclidean Mapping + ETF classifier.

    This is the model trained and served by the Streamlit app.
    """

    def __init__(self, in_channels: int = 384, reduced_dim: int = 64,
                 num_classes: int = 6, lambda_shrink: float = 0.2):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, reduced_dim, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(8, reduced_dim)
        self.cov_pool = CovariancePooling(lambda_shrink=lambda_shrink)
        self.flat_dim = reduced_dim * (reduced_dim + 1) // 2
        self.norm = nn.LayerNorm(self.flat_dim)
        self.classifier = ETFFixedClassifier(num_classes, self.flat_dim)

    def forward(self, x):
        x = self.projection(x)
        x = self.gn(x)
        x = self.cov_pool(x)
        x = self.norm(x)
        x = F.normalize(x, p=2, dim=1)
        return self.classifier(x)

    # ── Helpers used by predict.py / evaluation.py for the "Feature
    # Visualization" panel and for OSR scoring that needs intermediate
    # tensors (pre-normalisation embeddings, raw covariance, etc.) ──
    @torch.no_grad()
    def project_and_norm(self, x):
        """Run the projection + GroupNorm stage only (B, reduced_dim, H, W)."""
        x = self.projection(x)
        x = self.gn(x)
        return x

    @torch.no_grad()
    def embedding(self, x):
        """Final L2-normalised embedding fed to the classifier (B, flat_dim)."""
        x = self.project_and_norm(x)
        x = self.cov_pool(x)
        x = self.norm(x)
        return F.normalize(x, p=2, dim=1)


def build_model(reduced_dim: int, num_classes: int, lambda_shrink: float,
                 in_channels: int = 384) -> CovarianceETFModel:
    """Factory used by app.py / trainer.py so the model-construction logic
    lives in one place."""
    return CovarianceETFModel(
        in_channels=in_channels,
        reduced_dim=reduced_dim,
        num_classes=num_classes,
        lambda_shrink=lambda_shrink,
    )
