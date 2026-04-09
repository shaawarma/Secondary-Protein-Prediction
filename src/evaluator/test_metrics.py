"""
Q8/Q3 evaluation metrics and plotting for protein secondary structure prediction.

Q8 class order: H=0, E=1, L=2, T=3, S=4, G=5, B=6, I=7 (matches dataset Q8_LABEL_DICT).
Q3 mapping: 0,5,7 -> Helix (H,G,I); 1,6 -> Strand (E,B); 2,3,4 -> Coil (L,T,S).
"""

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
)
from torch.utils.data import DataLoader

from src.config import Q8_CLASS_ORDER, WINDOW_SIZE

# ---------------------------------------------------------------------------
# Q8 / Q3 label definitions (must match dataset Q8_LABEL_DICT)
# ---------------------------------------------------------------------------

# target_names for classification_report (must match dataset Q8_LABEL_DICT)
Q8_LABELS = list(Q8_CLASS_ORDER)  # ['H','E','L','T','S','G','B','I']
Q8_NUM_CLASSES = len(Q8_LABELS)

# Q3 reduction (canonical indices): Helix [0,5,7] (H,G,I); Strand [1,6] (E,B); Coil [2,3,4] (L,T,S)
_Q8_TO_Q3 = np.array([0, 1, 2, 2, 2, 0, 1, 0])  # index 0..7 -> H,E,L,T,S,G,B,I
Q3_LABELS = ["H", "E", "C"]  # Helix, Strand, Coil


def q8_to_q3(q8_indices: np.ndarray) -> np.ndarray:
    """
    Map Q8 class indices to Q3 class indices.
    Q8 indices 0,5,7 (H,G,I) -> Helix; 1,6 (E,B) -> Strand; 2,3,4 (L,T,S) -> Coil.
    """
    q8 = np.asarray(q8_indices, dtype=np.int64)
    return _Q8_TO_Q3[np.clip(q8, 0, Q8_NUM_CLASSES - 1)]


# ---------------------------------------------------------------------------
# Batch aggregation (run model once, collect all preds/labels)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_predictions_and_labels(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Run model over the full DataLoader and aggregate predictions and labels
    into NumPy arrays. Keeps only small tensors on GPU per batch to avoid
    memory overhead.

    Returns:
        y_true: (N,) int array of ground-truth Q8 class indices
        y_pred: (N,) int array of predicted Q8 class indices
        avg_loss: scalar mean loss over the loader
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.eval()

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    for inputs, labels in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        targets = labels.argmax(dim=-1).long()

        outputs = model(inputs)
        
        if outputs.ndim == 2:
            targets = targets[:, WINDOW_SIZE // 2]
        elif outputs.ndim == 3:
            outputs = outputs.view(-1, outputs.size(-1))
            targets = targets.view(-1)

        loss = criterion(outputs, targets)

        num_preds = outputs.size(0)
        total_loss += loss.item() * num_preds
        total_samples += num_preds

        preds = outputs.argmax(dim=-1)
        # Move to CPU and numpy immediately to free GPU memory
        all_preds.append(preds.cpu().numpy())
        all_labels.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / max(total_samples, 1)

    return y_true, y_pred, avg_loss


# ---------------------------------------------------------------------------
# Q8 metrics
# ---------------------------------------------------------------------------


def compute_q8_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """
    Compute Q8 metrics: Accuracy, MCC (multiclass), and full classification report.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=Q8_LABELS,
        labels=list(range(len(Q8_LABELS))),
        digits=4,
        zero_division=0,
    )

    return {
        "q8_accuracy": float(acc),
        "q8_mcc": float(mcc),
        "q8_classification_report": report,
    }


# ---------------------------------------------------------------------------
# Q3 metrics
# ---------------------------------------------------------------------------


def compute_q3_metrics(y_true_q8: np.ndarray, y_pred_q8: np.ndarray) -> dict[str, Any]:
    """
    Map Q8 to Q3 and compute Q3 Accuracy and Q3 MCC.
    """
    y_true_q3 = q8_to_q3(y_true_q8)
    y_pred_q3 = q8_to_q3(y_pred_q8)

    q3_acc = accuracy_score(y_true_q3, y_pred_q3)
    q3_mcc = matthews_corrcoef(y_true_q3, y_pred_q3)

    return {
        "q3_accuracy": float(q3_acc),
        "q3_mcc": float(q3_mcc),
    }


# ---------------------------------------------------------------------------
# Confusion matrix and plotting
# ---------------------------------------------------------------------------


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str] | None = None
) -> np.ndarray:
    """Compute confusion matrix; default labels are Q8."""
    if labels is None:
        labels = Q8_LABELS
    return confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_labels: list[str],
    title: str = "Confusion Matrix (Q8)",
    save_path: str | None = None,
    figsize: tuple[int, int] = (8, 7),
) -> None:
    """
    Plot confusion matrix as a heatmap with matplotlib and seaborn.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
        cbar_kws={"label": "Count"},
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------


def run_full_evaluation(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
    results_dir: str = "results",
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """
    Run full Q8/Q3 evaluation: collect predictions, compute all metrics,
    save classification report and confusion matrix plot to results_dir.

    Returns:
        Dictionary with keys: q8_accuracy, q8_mcc, q8_classification_report,
        q3_accuracy, q3_mcc, confusion_matrix (ndarray), avg_loss, and
        paths to saved files.
    """
    y_true, y_pred, avg_loss = collect_predictions_and_labels(
        model, data_loader, device, criterion
    )

    q8_metrics = compute_q8_metrics(y_true, y_pred)
    q3_metrics = compute_q3_metrics(y_true, y_pred)
    cm = compute_confusion_matrix(y_true, y_pred, Q8_LABELS)

    os.makedirs(results_dir, exist_ok=True)

    # Save text report
    report_path = os.path.join(results_dir, "classification_report_q8.txt")
    with open(report_path, "w") as f:
        f.write("Q8 Classification Report\n")
        f.write("=" * 50 + "\n")
        f.write(q8_metrics["q8_classification_report"])
        f.write("\n\nQ8 Accuracy: {:.4f}\n".format(q8_metrics["q8_accuracy"]))
        f.write("Q8 MCC: {:.4f}\n".format(q8_metrics["q8_mcc"]))
        f.write("\nQ3 Accuracy: {:.4f}\n".format(q3_metrics["q3_accuracy"]))
        f.write("Q3 MCC: {:.4f}\n".format(q3_metrics["q3_mcc"]))
        f.write("\nAvg loss: {:.4f}\n".format(avg_loss))

    # Save confusion matrix plot
    cm_plot_path = os.path.join(results_dir, "confusion_matrix_q8.png")
    plot_confusion_matrix_heatmap(
        cm,
        Q8_LABELS,
        title="Q8 Confusion Matrix",
        save_path=cm_plot_path,
    )

    # Optionally save Q3 confusion matrix
    y_true_q3 = q8_to_q3(y_true)
    y_pred_q3 = q8_to_q3(y_pred)
    cm_q3 = compute_confusion_matrix(y_true_q3, y_pred_q3, Q3_LABELS)
    cm_q3_path = os.path.join(results_dir, "confusion_matrix_q3.png")
    plot_confusion_matrix_heatmap(
        cm_q3,
        Q3_LABELS,
        title="Q3 Confusion Matrix",
        save_path=cm_q3_path,
    )

    return {
        "q8_accuracy": q8_metrics["q8_accuracy"],
        "q8_mcc": q8_metrics["q8_mcc"],
        "q8_classification_report": q8_metrics["q8_classification_report"],
        "q3_accuracy": q3_metrics["q3_accuracy"],
        "q3_mcc": q3_metrics["q3_mcc"],
        "confusion_matrix": cm,
        "avg_loss": avg_loss,
        "report_path": report_path,
        "confusion_matrix_plot_path": cm_plot_path,
        "confusion_matrix_q3_plot_path": cm_q3_path,
    }
