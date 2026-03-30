import glob
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    DROPOUT,
    LOG_PATH,
    MODEL_TYPE_BASELINE,
    MODEL_TYPE_CNN_BILSTM,
    NUM_CLASSES,
    NUM_FEATURES,
    WINDOW_SIZE,
)
from src.data_preprocessing.dataPreProcessing import (
    load_raw_data,
    preprocess_dataset,
    ProteinDataset,
)
from src.evaluator.test_metrics import run_full_evaluation
from src.models.baseline_cnn import CNN
from src.models.cnn_plus_bilstm import CNN_BiLSTM
from src.utils.logger import get_latest_run_dir

RESULTS_DIR = "results"


def _load_run_config(run_dir: str) -> dict:
    path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _resolve_checkpoint(run_dir: str, config: dict) -> str:
    # Prefer checkpoint filename stored in summary.json (written at end of training),
    # so we evaluate the actual best checkpoint rather than the newest epoch file.
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            preferred_from_summary = summary.get("checkpoint_filename")
            if preferred_from_summary:
                p = os.path.join(run_dir, str(preferred_from_summary))
                if os.path.isfile(p):
                    return p
        except Exception:
            pass

    preferred = config.get("checkpoint_filename")
    candidates = []
    if preferred:
        candidates.append(os.path.join(run_dir, preferred))
    for name in (
        "best_Baseline_CNN.pth",
        "best_CNN_plus_BiLSTM.pth",
        "best_model.pth",
    ):
        p = os.path.join(run_dir, name)
        if p not in candidates:
            candidates.append(p)
    pattern = os.path.join(run_dir, "model_*_epoch*.pth")
    for p in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        if p not in candidates:
            candidates.insert(0, p)
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[0] if candidates else os.path.join(run_dir, "best_model.pth")


def _build_eval_model(model_type: str, device: str) -> nn.Module:
    if model_type == MODEL_TYPE_CNN_BILSTM:
        return CNN_BiLSTM(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            window_size=WINDOW_SIZE,
            dropout=DROPOUT,
        ).to(device)
    return CNN(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        window_size=WINDOW_SIZE,
        dropout=DROPOUT,
    ).to(device)


def _load_checkpoint(checkpoint_path: str, device: str):
    """Load state_dict with weights_only=True when supported (avoids FutureWarning)."""
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def run_evaluation(
    data_filename: str = "cb513+profile_split1.npy",
    device: str | None = None,
    results_dir: str | None = None,
) -> None:
    """
    Run full Q8/Q3 evaluation on the test set. If a training run exists
    (logs/latest_run.txt), results and checkpoint are read/written to that
    same timestamped folder (logs/YYYY-MM-DD_HH-MM_{model_type}/).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Use same timestamped folder as last training run when available
    run_dir = get_latest_run_dir(LOG_PATH)
    model_type = MODEL_TYPE_BASELINE
    if results_dir is None and run_dir is not None:
        results_dir = run_dir
        config = _load_run_config(run_dir)
        model_type = config.get("model_type", MODEL_TYPE_BASELINE)
        checkpoint_file = _resolve_checkpoint(run_dir, config)
    else:
        results_dir = results_dir or RESULTS_DIR
        checkpoint_file = os.path.join(CHECKPOINT_PATH, "best_window_cnn.pt")

    print(f"[EVAL] Using device: {device}")
    print(f"[EVAL] Results will be saved to: {results_dir}")
    print(f"[EVAL] model_type={model_type}")

    try:
        raw_data = load_raw_data(data_filename)
        X, Y = preprocess_dataset(raw_data)

        dataset = ProteinDataset(X, Y)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

        model = _build_eval_model(model_type, device)
        model.eval()

        if not os.path.exists(checkpoint_file):
            raise FileNotFoundError(
                f"Checkpoint not found at {checkpoint_file}. "
                "Train first (train_cpu.py or train_gpu.py). If you changed logging/checkpoint naming, re-run training so evaluate can find model_*_epoch*.pth."
            )

        state_dict = _load_checkpoint(checkpoint_file, device)
        model.load_state_dict(state_dict)

        metrics = run_full_evaluation(
            model,
            loader,
            device,
            results_dir=results_dir,
            criterion=nn.CrossEntropyLoss(),
        )

        print("\n[EVAL] Q8  Accuracy: {:.4f}  MCC: {:.4f}".format(metrics["q8_accuracy"], metrics["q8_mcc"]))
        print("[EVAL] Q3  Accuracy: {:.4f}  MCC: {:.4f}".format(metrics["q3_accuracy"], metrics["q3_mcc"]))
        print("[EVAL] Avg loss: {:.4f}".format(metrics["avg_loss"]))
        print("[EVAL] Classification report saved to:", metrics["report_path"])
        print("[EVAL] Q8 confusion matrix plot saved to:", metrics["confusion_matrix_plot_path"])
        print("[EVAL] Q3 confusion matrix plot saved to:", metrics["confusion_matrix_q3_plot_path"])

    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    run_evaluation()


