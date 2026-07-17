"""
trainer.py
──────────
Training loop for CovarianceETFModel. Refactored from the notebook's
`train_model` so it can drive Streamlit's live progress bars / charts via
an `on_epoch_end` callback, instead of only printing to stdout.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def collect_trainable_params(model):
    """Same parameter-collection logic as the original notebook: the
    projection conv, GroupNorm, LayerNorm, any plain Linear classifier
    (VectorBaseline), and the ETF classifier's learnable temperature."""
    trainable_params = []
    for attr in ["projection", "gn", "norm"]:
        if hasattr(model, attr):
            trainable_params.extend(list(getattr(model, attr).parameters()))
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
        trainable_params.extend(list(model.classifier.parameters()))
    if hasattr(model, "classifier") and hasattr(model.classifier, "scale"):
        trainable_params.append(model.classifier.scale)
    return trainable_params


def train_model(model, train_feats, train_labels, val_feats, val_labels,
                 epochs: int = 30, lr: float = 1e-3, batch_size: int = 32,
                 device: str = "cuda", on_epoch_end=None):
    """Train `model` in place and return (model, history).

    on_epoch_end, if given, is called as
        on_epoch_end(epoch, epochs, train_loss, val_loss, val_acc)
    after every epoch — this is how app.py drives the live Streamlit
    progress bar and loss/accuracy charts.
    """
    model = model.to(device)

    optimizer = torch.optim.Adam(collect_trainable_params(model), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_dataset = TensorDataset(train_feats, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            logits = model(feats)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / max(len(train_loader), 1)
        history["train_loss"].append(avg_train_loss)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_feats.to(device))
            val_loss = criterion(val_logits, val_labels.to(device)).item()
            preds = val_logits.argmax(dim=1)
            val_acc = (preds == val_labels.to(device)).float().mean().item()
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if on_epoch_end is not None:
            on_epoch_end(epoch, epochs, avg_train_loss, val_loss, val_acc)

    return model, history
