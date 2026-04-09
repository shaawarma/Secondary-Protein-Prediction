import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import numpy as np
from sklearn.metrics import matthews_corrcoef

from src.config import WINDOW_SIZE


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
    criterion: nn.Module | None = None,
) -> tuple[float, float]:
    """
    Run evaluation loop. Model is set to eval() and gradients disabled.

    Returns:
        (avg_loss, accuracy) over the given dataloader.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, labels in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        # Convert one-hot labels to class indices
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

        preds = outputs.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += num_preds

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)

    return avg_loss, accuracy


@torch.no_grad()
def evaluate_with_mcc(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
    criterion: nn.Module | None = None,
) -> tuple[float, float, float]:
    """
    Run evaluation loop and compute validation MCC (for early stopping).
    Aggregates all batch predictions/labels to NumPy arrays then computes MCC.

    Returns:
        (avg_loss, accuracy, mcc) over the given dataloader.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.eval()

    all_preds = []
    all_targets = []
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

        all_preds.append(outputs.argmax(dim=-1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    accuracy = (y_pred == y_true).mean()
    mcc = matthews_corrcoef(y_true, y_pred) if len(y_true) > 0 else 0.0

    return float(avg_loss), float(accuracy), float(mcc)


