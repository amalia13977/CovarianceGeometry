"""
covariance.py
─────────────
The geometric core of the pipeline: second-order (covariance) pooling,
the Log-Euclidean mapping, and the fixed simplex-ETF classifier.

Unchanged from the original notebook other than being lifted out into
their own module so `model.py`, `predict.py` and `evaluation.py` can all
import them without re-defining the classes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CovariancePooling(nn.Module):
    """Compute a per-sample covariance matrix and apply the Log-Euclidean
    mapping to it.

    - Shrinkage regularisation (instead of a bare epsilon*I) keeps the
      covariance matrix symmetric positive-definite (SPD) so the matrix
      logarithm is always well defined.
    - The matrix log is computed via eigendecomposition, NOT elementwise,
      since log(cov) != elementwise-log(cov) for non-diagonal matrices.
    - Only the upper triangle is kept (the matrix is symmetric), using
      `torch.triu_indices`.
    """

    def __init__(self, lambda_shrink: float = 0.2):
        super().__init__()
        self.lambda_shrink = lambda_shrink

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map (B, C, H, W)
        Returns:
            Flattened upper-triangular of the log-covariance, (B, C*(C+1)//2)
        """
        B, C, H, W = x.shape
        N = H * W

        x = x.view(B, C, N)
        x_centered = x - x.mean(dim=2, keepdim=True)

        # Sample covariance: (1/(N-1)) * X @ X^T
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / max(N - 1, 1)

        # Shrinkage regularisation: cov = (1 - lambda) * cov + lambda * I
        I = torch.eye(C, device=cov.device).unsqueeze(0)
        cov = (1 - self.lambda_shrink) * cov + self.lambda_shrink * I

        # Matrix logarithm via eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)
        log_eigenvalues = torch.log(eigenvalues)
        log_cov = eigenvectors @ torch.diag_embed(log_eigenvalues) @ eigenvectors.transpose(1, 2)

        triu_indices = torch.triu_indices(C, C, offset=0)
        triu_values = log_cov[:, triu_indices[0], triu_indices[1]]
        return triu_values

    def raw_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """Same as forward() but stops BEFORE the matrix log, returning the
        raw (shrinkage-regularised) covariance matrix — useful for the
        feature-visualization panel."""
        B, C, H, W = x.shape
        N = H * W
        x = x.view(B, C, N)
        x_centered = x - x.mean(dim=2, keepdim=True)
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / max(N - 1, 1)
        I = torch.eye(C, device=cov.device).unsqueeze(0)
        cov = (1 - self.lambda_shrink) * cov + self.lambda_shrink * I
        return cov

    def log_covariance(self, cov: torch.Tensor) -> torch.Tensor:
        """Apply just the matrix-log step to an already-computed covariance
        matrix (B, C, C) — used together with raw_covariance() for the
        feature-visualization panel."""
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)
        log_eigenvalues = torch.log(eigenvalues)
        return eigenvectors @ torch.diag_embed(log_eigenvalues) @ eigenvectors.transpose(1, 2)


class ETFFixedClassifier(nn.Module):
    """Fixed simplex-ETF (Equiangular Tight Frame) classifier with a
    learnable temperature/scale.

    The classifier weights are the vertices of a simplex ETF — fixed,
    not learned — which is the geometry that unconstrained features
    naturally collapse to under cross-entropy training with enough
    capacity ("Neural Collapse"). Only the temperature is learned, which
    fixes the weak-gradient / flat-softmax problem in the low-data
    regime.
    """

    def __init__(self, num_classes: int, feature_dim: int):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        e = torch.eye(num_classes)
        u = e - (1 / num_classes) * torch.ones(num_classes, num_classes)
        w = u / torch.norm(u, dim=1, keepdim=True)

        if feature_dim < num_classes:
            raise ValueError(
                f"feature_dim ({feature_dim}) must be >= num_classes ({num_classes}). "
                "Increase the Covariance Dimension in the sidebar."
            )
        padding = torch.zeros(num_classes, feature_dim - num_classes)
        w_padded = torch.cat([w, padding], dim=1)  # (K, feature_dim)

        self.register_buffer("weight", w_padded)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, feature_dim) L2-normalised features."""
        return self.scale * F.linear(x, self.weight)
