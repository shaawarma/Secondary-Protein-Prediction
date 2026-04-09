import copy
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.config import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_METRIC,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    LEARNING_RATE,
    LOG_PATH,
    MODEL_TYPE_BASELINE,
    MODEL_TYPE_CNN_BILSTM,
    MODEL_TYPE_CNN_BILSTM_ATTENTION,
    NUM_CLASSES,
    NUM_FEATURES,
    WINDOW_SIZE,
)
from src.data_preprocessing.dataPreProcessing import (
    load_raw_data,
    preprocess_dataset,
    ProteinDataset,
)
from src.evaluator.evaluator import evaluate_with_mcc
from src.evaluator.test_metrics import run_full_evaluation
from src.models.baseline_cnn import CNN
from src.models.cnn_plus_bilstm import CNN_BiLSTM
from src.models.cnn_bilstm_attention import CNN_BiLSTM_Attention
from src.utils.logger import ExperimentLogger
from src.utils.logger import format_duration


def _model_slug(model_type: str) -> str:
    if model_type == MODEL_TYPE_BASELINE:
        return "baseline_cnn"
    if model_type == MODEL_TYPE_CNN_BILSTM:
        return "cnn_bilstm"
    if model_type == MODEL_TYPE_CNN_BILSTM_ATTENTION:
        return "cnn_bilstm_attention"
    return "model"


def _load_state_dict(model: nn.Module, state_dict: dict) -> None:
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state_dict)
        return
    model.load_state_dict(state_dict)


def _resolve_model_choice(choice: int | str) -> str:
    if isinstance(choice, str):
        c = choice.strip().lower()
        if c in ("1", "baseline", "cnn", "windowcnn", "window_cnn"):
            return MODEL_TYPE_BASELINE
        if c in ("2", "bilstm", "cnn_bilstm", "hybrid", "cnn_plus_bilstm"):
            return MODEL_TYPE_CNN_BILSTM
        if c in ("3", "attention", "cnn_bilstm_attention"):
            return MODEL_TYPE_CNN_BILSTM_ATTENTION
        raise ValueError(
            f"Unknown model choice string: {choice!r}. Use 1, 2, or 3."
        )
    if choice == 1:
        return MODEL_TYPE_BASELINE
    if choice == 2:
        return MODEL_TYPE_CNN_BILSTM
    if choice == 3:
        return MODEL_TYPE_CNN_BILSTM_ATTENTION
    raise ValueError(f"Unknown model choice: {choice}. Use 1, 2, or 3.")


def _build_model(model_type: str, device: torch.device) -> nn.Module:
    if model_type == MODEL_TYPE_BASELINE:
        return CNN(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            window_size=WINDOW_SIZE,
            dropout=DROPOUT,
        ).to(device)
    if model_type == MODEL_TYPE_CNN_BILSTM:
        return CNN_BiLSTM(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            window_size=WINDOW_SIZE,
            dropout=DROPOUT,
        ).to(device)
    if model_type == MODEL_TYPE_CNN_BILSTM_ATTENTION:
        return CNN_BiLSTM_Attention(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            window_size=WINDOW_SIZE,
            dropout=DROPOUT,
        ).to(device)
    raise ValueError(f"Unknown model_type: {model_type}")


def _maybe_dataparallel(model: nn.Module, device: torch.device) -> nn.Module:
    """Use DataParallel on CUDA when multiple GPUs are visible."""
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        return nn.DataParallel(model)
    return model


def _state_dict_for_save(model: nn.Module) -> dict:
    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def _create_loaders(
    X, Y, batch_size: int, val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train/validation DataLoaders from full dataset arrays.
    """
    dataset = ProteinDataset(X, Y)

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def _compute_class_weights(Y: np.ndarray, num_classes: int) -> torch.Tensor:
    """
    Compute class weights from training label distribution.
    Weight_k = 1 / (frequency_k + epsilon) so minority classes get higher weight.
    Epsilon avoids division by zero when a class has 0 samples.
    """
    EPSILON = 1e-6  # avoid division by zero for classes with 0 samples
    Y = np.asarray(Y)
    class_indices = np.argmax(Y, axis=-1).flatten()

    counts = np.bincount(class_indices, minlength=num_classes).astype(np.float64)
    # 1 / (count + epsilon) to handle zero-count classes
    weights = 1.0 / (counts + EPSILON)
    weights = weights / (weights.mean() + 1e-8)  # normalize
    return torch.tensor(weights, dtype=torch.float32)


def train(
    data_filename: str = "cb513+profile_split1.npy",
    device: Optional[torch.device | str] = None,
    resource_tag: Optional[str] = None,
    max_samples: Optional[int] = None,
    model_choice: int | str = 1,
) -> nn.Module:
    """
    Main training entry-point.

    Args:
        data_filename: .npy file in the data directory to use for training.
        device: torch.device or string; if None, auto-select cuda or cpu.
        resource_tag: "cpu" | "gpu" for logging/checkpoint naming; if None, inferred from device.
        max_samples: optionally limit number of windows for quick tests.
        model_choice: 1 -> baseline CNN; 2 -> CNN_BiLSTM; 3 -> CNN_BiLSTM_Attention.

    Returns:
        The trained model with best-validation weights restored before return.
    """
    model_type = _resolve_model_choice(model_choice)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif not isinstance(device, torch.device):
        device = torch.device(device)

    if resource_tag is None:
        resource_tag = "gpu" if device.type == "cuda" else "cpu"

    resolved_device = device
    device_type = resolved_device.type
    device_label = resource_tag.upper()
    device_info: dict[str, str] = {
        "device": str(resolved_device),
        "device_type": device_type,
        "resource_tag": device_label,
        "model_name": model_type,
        "model_slug": _model_slug(model_type),
    }
    if device_type == "cuda" and torch.cuda.is_available():
        current_device = torch.cuda.current_device()
        device_info["cuda_device_name"] = torch.cuda.get_device_name(current_device)
        device_info["cuda_device_index"] = str(current_device)
        device_info["cuda_device_count"] = str(torch.cuda.device_count())
        device_info["data_parallel"] = str(
            device_type == "cuda" and torch.cuda.device_count() > 1
        )

    print(f"[INFO] Using device: {device_info['device']} (resource_tag={resource_tag})")
    if "cuda_device_name" in device_info:
        print(
            f"[INFO] CUDA device info: index={device_info['cuda_device_index']}, "
            f"name={device_info['cuda_device_name']}, "
            f"count={device_info['cuda_device_count']}"
        )

    # -----------------------------
    # 0. Centralized logger
    # -----------------------------
    logger = ExperimentLogger(
        model_name=model_type, log_root=LOG_PATH, resource_tag=resource_tag
    )
    logger.log_parameters({
        "model_type": model_type,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "window_size": WINDOW_SIZE,
        "device": device_label,
    })

    try:
        # -----------------------------
        # 1. Load and preprocess data
        # -----------------------------
        raw_data = load_raw_data(data_filename)
        X, Y = preprocess_dataset(raw_data)

        if max_samples is not None:
            X = X[:max_samples]
            Y = Y[:max_samples]
            print(f"[INFO] Using subset of data: {len(X)} samples")

        train_loader, val_loader = _create_loaders(X, Y, BATCH_SIZE)

        # -----------------------------
        # 2. Class weights from (canonical) training distribution; I (index 7) gets large weight when rare
        # -----------------------------
        class_weights = _compute_class_weights(Y, NUM_CLASSES).to(resolved_device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("[INFO] Class weights (1/(count+eps)) from training labels; minority classes (e.g. I) boosted.")

        # -----------------------------
        # 3. Model, optimizer (optional DataParallel on multi-GPU CUDA)
        # -----------------------------
        base_model = _build_model(model_type, resolved_device)
        model = _maybe_dataparallel(base_model, resolved_device)
        if isinstance(model, nn.DataParallel):
            print("[INFO] Using nn.DataParallel across", torch.cuda.device_count(), "GPUs")

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # -----------------------------
        # 4. Training loop with early stopping
        # -----------------------------
        best_val_acc = 0.0
        if EARLY_STOPPING_METRIC == "val_mcc":
            best_metric = -1.0
            better = lambda cur, best: cur > best
        else:
            best_metric = float("inf")
            better = lambda cur, best: cur < best

        epochs_without_improvement = 0
        best_checkpoint_name = "best_model.pth"
        best_checkpoint_basename: str | None = None
        best_state_dict: dict | None = None
        epochs_completed = 0
        should_stop = False
        training_start_time = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):
            epoch_start_time = time.perf_counter()
            model.train()
            running_loss = 0.0
            running_correct = 0
            total = 0

            for inputs, labels in train_loader:
                inputs = inputs.to(resolved_device)
                labels = labels.to(resolved_device)

                targets = labels.argmax(dim=-1).long()

                optimizer.zero_grad()
                outputs = model(inputs)
                
                if outputs.ndim == 2:
                    targets = targets[:, WINDOW_SIZE // 2]
                elif outputs.ndim == 3:
                    outputs = outputs.view(-1, NUM_CLASSES)
                    targets = targets.view(-1)

                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                num_preds = outputs.size(0)
                running_loss += loss.item() * num_preds
                preds = outputs.argmax(dim=-1)
                running_correct += (preds == targets).sum().item()
                total += num_preds

            train_loss = running_loss / max(total, 1)
            train_acc = running_correct / max(total, 1)

            val_loss, val_acc, val_mcc = evaluate_with_mcc(
                model, val_loader, resolved_device, criterion
            )
            epoch_duration_sec = time.perf_counter() - epoch_start_time

            saved_checkpoint = ""
            if EARLY_STOPPING_METRIC == "val_mcc":
                current_metric = val_mcc
            else:
                current_metric = val_loss

            print(
                f"[Epoch {epoch}/{EPOCHS}] "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_mcc={val_mcc:.4f}, "
                f"duration={epoch_duration_sec:.2f}s ({format_duration(epoch_duration_sec)})"
            )

            if better(current_metric, best_metric):
                best_metric = current_metric
                best_val_acc = val_acc
                epochs_without_improvement = 0
                best_state_dict = copy.deepcopy(_state_dict_for_save(model))
                checkpoint_file = logger.checkpoint_path(best_checkpoint_name)
                torch.save(best_state_dict, checkpoint_file)
                best_checkpoint_basename = best_checkpoint_name
                saved_checkpoint = best_checkpoint_name
                print(
                    f"[INFO] New best model saved ({EARLY_STOPPING_METRIC}={best_metric:.4f})"
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                    print(
                        f"[INFO] Early stopping: no improvement for {EARLY_STOPPING_PATIENCE} epochs."
                    )
                    should_stop = True

            epochs_completed = epoch
            logger.append_epoch_metrics(
                {
                    "epoch": epoch,
                    "model_type": model_type,
                    "device_used": device_label,
                    "learning_rate": LEARNING_RATE,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_mcc": val_mcc,
                    "duration_sec": round(epoch_duration_sec, 4),
                    "duration_mmss": format_duration(epoch_duration_sec),
                    "saved_checkpoint": saved_checkpoint,
                },
            )

            if should_stop:
                break

        total_training_time_sec = time.perf_counter() - training_start_time
        avg_epoch_time_sec = total_training_time_sec / max(epochs_completed, 1)

        if best_state_dict is not None:
            _load_state_dict(model, best_state_dict)

        final_eval = run_full_evaluation(
            model=model,
            data_loader=val_loader,
            device=resolved_device,
            results_dir=logger.run_dir,
            criterion=criterion,
        )

        logger.log_summary({
            **device_info,
            "model_type": model_type,
            "checkpoint_filename": best_checkpoint_basename,
            "epochs_completed": epochs_completed,
            "configured_epochs": EPOCHS,
            "stopped_early": epochs_completed < EPOCHS,
            "early_stopping_metric": EARLY_STOPPING_METRIC,
            "best_metric": round(best_metric, 4),
            "final_q8_accuracy": round(final_eval["q8_accuracy"], 4),
            "final_q8_mcc": round(final_eval["q8_mcc"], 4),
            "final_q3_accuracy": round(final_eval["q3_accuracy"], 4),
            "final_q3_mcc": round(final_eval["q3_mcc"], 4),
            "classification_report_file": "classification_report_q8.txt",
            "confusion_matrix_q8_file": "confusion_matrix_q8.png",
            "confusion_matrix_q3_file": "confusion_matrix_q3.png",
            "training_history_file": "training_history.csv",
            "total_training_time_sec": round(total_training_time_sec, 4),
            "total_training_time_mmss": format_duration(total_training_time_sec),
            "average_seconds_per_epoch": round(avg_epoch_time_sec, 4),
            "average_epoch_time_mmss": format_duration(avg_epoch_time_sec),
        })

        print(
            "[INFO] Total training time: "
            f"{total_training_time_sec:.2f}s ({format_duration(total_training_time_sec)})"
        )
        print(
            "[INFO] Average seconds per epoch: "
            f"{avg_epoch_time_sec:.2f}s ({format_duration(avg_epoch_time_sec)})"
        )
        print(f"[INFO] Training finished. Best val_acc={best_val_acc:.4f}")
        print(f"[INFO] Session artifacts saved in: {logger.run_dir}")
        return model

    except Exception as e:
        # Top-level exception handling for clearer debugging
        print(f"[ERROR] Training failed: {e}")
        raise


def train_cpu(
    data_filename: str = "cb513+profile_split1.npy",
    max_samples: Optional[int] = None,
    model_choice: int | str = 1,
) -> nn.Module:
    """Train on CPU (torch.device('cpu'), resource_tag cpu)."""
    return train(
        data_filename=data_filename,
        device=torch.device("cpu"),
        resource_tag="cpu",
        max_samples=max_samples,
        model_choice=model_choice,
    )


def train_gpu(
    data_filename: str = "cb513+profile_split1.npy",
    max_samples: Optional[int] = None,
    model_choice: int | str = 1,
) -> nn.Module:
    """Train on CUDA (torch.device('cuda'), resource_tag gpu)."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check your PyTorch/CUDA installation "
            "or use train_cpu instead."
        )

    return train(
        data_filename=data_filename,
        device=torch.device("cuda"),
        resource_tag="gpu",
        max_samples=max_samples,
        model_choice=model_choice,
    )
