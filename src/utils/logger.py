"""
Centralized experiment logger for session-scoped training artifacts.

Run folder layout: logs/YYYYMMDD_HHMM_{model_name}_{device}/
"""

import csv
import json
import os
from datetime import datetime
from typing import Any

import numpy as np

class ExperimentLogger:
    """
    Handles timestamps, JSON configs, CSV training history, and heatmap saving.
    Run directory: log_root/YYYYMMDD_HHMM_{model_name}_{device}/
    """

    def __init__(
        self,
        model_name: str = "Baseline_CNN",
        log_root: str = "logs",
        resource_tag: str | None = None,
    ) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        folder_suffix = model_name
        if resource_tag:
            folder_suffix = f"{model_name}_{resource_tag.upper()}"
        self.run_dir = os.path.join(log_root, f"{timestamp}_{folder_suffix}")
        self._log_root = log_root
        self._model_name = model_name
        self._resource_tag = resource_tag
        os.makedirs(self.run_dir, exist_ok=True)

    # Fixed CSV schema so training_history.csv is always uniform.
    _TRAINING_CSV_FIELDS = [
        "epoch",
        "model_type",
        "device_used",
        "learning_rate",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_mcc",
        "duration_sec",
        "duration_mmss",
        "saved_checkpoint",
    ]

    def log_parameters(self, params: dict[str, Any]) -> str:
        """Save config and run parameters as config.json in the run directory."""
        path = os.path.join(self.run_dir, "config.json")
        with open(path, "w") as f:
            json.dump(params, f, indent=2)
        return path

    def log_training_history(
        self,
        history: list[dict[str, Any]],
        *,
        filename: str = "training_history.csv",
    ) -> str:
        """
        Save training history (list of dicts per epoch) to CSV.
        Expected keys: epoch, train_loss, train_acc, val_loss, val_acc, val_mcc (or subset).
        """
        path = os.path.join(self.run_dir, filename)
        if not history:
            return path
        fieldnames = list(history[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
        return path

    def append_epoch_metrics(
        self,
        row: dict[str, Any],
        *,
        filename: str = "training_history.csv",
    ) -> str:
        """
        Append one epoch metrics row to training_history.csv.
        Creates the file and header if it doesn't exist yet.
        """
        path = os.path.join(self.run_dir, filename)
        file_exists = os.path.isfile(path)

        # Fill missing columns with empty values to keep CSV schema stable.
        normalized = {k: row.get(k, "") for k in self._TRAINING_CSV_FIELDS}

        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._TRAINING_CSV_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(normalized)

        return path

    def log_summary(
        self,
        summary: dict[str, Any],
        *,
        filename: str = "summary.json",
    ) -> str:
        """Save end-of-run summary metadata (timings, convergence, hardware, etc.)."""
        path = os.path.join(self.run_dir, filename)
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return path

    def save_heatmap(
        self,
        array: np.ndarray,
        filename: str,
        class_labels: list[str],
        title: str = "Confusion Matrix",
        figsize: tuple[int, int] = (8, 7),
    ) -> str:
        """Save a 2D array as a heatmap image in the run directory."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        path = os.path.join(self.run_dir, filename)
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            array,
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
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def checkpoint_path(self, name: str = "best_model.pth") -> str:
        """Return the path where the checkpoint should be saved in this run."""
        return os.path.join(self.run_dir, name)


def get_latest_run_dir(log_root: str = "logs") -> str | None:
    """
    Return the most recently modified run directory under `log_root`.
    This avoids writing path-tracking text files.
    """
    if not os.path.isdir(log_root):
        return None

    subdirs = [
        os.path.join(log_root, d)
        for d in os.listdir(log_root)
        if os.path.isdir(os.path.join(log_root, d))
    ]
    if not subdirs:
        return None

    return max(subdirs, key=os.path.getmtime)


def format_duration(seconds: float) -> str:
    """
    Human-readable duration string:
      - MM:SS when under 1 hour
      - HH:MM:SS otherwise
    """
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
