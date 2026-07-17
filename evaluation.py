"""
evaluation.py
─────────────
Closed-set and open-set evaluation metrics.

Closed-set: Accuracy, Precision, Recall, F1, Confusion Matrix
   (computed on known-class test samples only, since only known
   classes have a meaningful ground-truth class id here).

Open-set: AUROC, AUPR, FPR@95TPR, OSCR, Known Accuracy,
   Unknown Detection Rate — using the softmax-confidence anomaly
   score, exactly as in the notebook's `evaluate_open_set`.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils import softmax_confidence


def compute_fpr_at_95_tpr(y_true, y_score) -> float:
    """False Positive Rate at 95% True Positive Rate."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(tpr >= 0.95)[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def compute_oscr(known_scores: np.ndarray, known_correct: np.ndarray,
                  unknown_scores: np.ndarray) -> float:
    """Open-Set Classification Rate: area under the curve of
    Correct-Classification-Rate (CCR) vs. False-Positive-Rate (FPR) as
    the accept/reject threshold on the unknown-ness score is swept.

    A sample is "accepted" as known when its unknown-score <= threshold.
    CCR = fraction of known samples accepted AND correctly classified.
    FPR = fraction of unknown samples incorrectly accepted as known.
    """
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return 0.0

    thresholds = np.unique(np.concatenate([known_scores, unknown_scores]))
    n_known = len(known_scores)
    n_unknown = len(unknown_scores)

    ccr_list, fpr_list = [], []
    for th in thresholds:
        accepted_known = known_scores <= th
        ccr = np.sum(accepted_known & known_correct) / n_known
        fpr = np.sum(unknown_scores <= th) / n_unknown
        ccr_list.append(ccr)
        fpr_list.append(fpr)

    order = np.argsort(fpr_list)
    fpr_sorted = np.array(fpr_list)[order]
    ccr_sorted = np.array(ccr_list)[order]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(ccr_sorted, fpr_sorted))


@torch.no_grad()
def run_full_evaluation(model, test_feats, test_labels, known_classes, device="cuda"):
    """Single entry point used by app.py: runs the model once and returns
    every metric + curve the Evaluation section needs.
    """
    model.eval()
    logits = model(test_feats.to(device))
    preds, conf, unknown_score = softmax_confidence(logits)
    preds = preds.cpu().numpy()
    unknown_score = unknown_score.cpu().numpy()

    labels_np = test_labels.numpy()
    known_mask = np.isin(labels_np, known_classes)

    # ── Closed-set metrics (known-class samples only) ───────────────
    known_preds = preds[known_mask]
    known_labels_raw = labels_np[known_mask]
    known_labels_mapped = np.array([known_classes.index(l) for l in known_labels_raw])

    closed_acc = accuracy_score(known_labels_mapped, known_preds)
    precision = precision_score(known_labels_mapped, known_preds, average="macro", zero_division=0)
    recall = recall_score(known_labels_mapped, known_preds, average="macro", zero_division=0)
    f1 = f1_score(known_labels_mapped, known_preds, average="macro", zero_division=0)
    cm = confusion_matrix(known_labels_mapped, known_preds, labels=list(range(len(known_classes))))

    # ── Open-set metrics ─────────────────────────────────────────────
    y_true_open = (~known_mask).astype(int)  # 1 = unknown, 0 = known
    auroc = roc_auc_score(y_true_open, unknown_score)
    aupr = average_precision_score(y_true_open, unknown_score)
    fpr95 = compute_fpr_at_95_tpr(y_true_open, unknown_score)

    known_correct = (known_preds == known_labels_mapped)
    oscr = compute_oscr(unknown_score[known_mask], known_correct, unknown_score[~known_mask])

    fpr_curve, tpr_curve, _ = roc_curve(y_true_open, unknown_score)
    pr_precision, pr_recall, _ = precision_recall_curve(y_true_open, unknown_score)

    return {
        "closed_set": {
            "accuracy": closed_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm,
        },
        "open_set": {
            "auroc": auroc,
            "aupr": aupr,
            "fpr95": fpr95,
            "oscr": oscr,
            "known_accuracy": closed_acc,
            "unknown_detection_rate": recall_score(y_true_open, (unknown_score >= 0.5).astype(int), zero_division=0),
        },
        "roc_curve": {"fpr": fpr_curve, "tpr": tpr_curve},
        "pr_curve": {"precision": pr_precision, "recall": pr_recall},
        "raw": {
            "preds": preds,
            "unknown_score": unknown_score,
            "known_mask": known_mask,
        },
    }


def unknown_detection_rate_at_threshold(unknown_score: np.ndarray, known_mask: np.ndarray,
                                         threshold: float) -> float:
    """Fraction of TRUE unknown samples whose unknown_score >= threshold,
    i.e. the detection rate at the threshold the user picked with the
    sidebar slider (rather than the fixed 0.5 used in run_full_evaluation)."""
    unknown_scores_true = unknown_score[~known_mask]
    if len(unknown_scores_true) == 0:
        return 0.0
    return float(np.mean(unknown_scores_true >= threshold))
