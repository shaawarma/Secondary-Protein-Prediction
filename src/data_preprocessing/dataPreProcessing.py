import numpy as np
import os
from src.config import (
    DATA_PATH,
    NUM_CLASSES,
    NUM_FEATURES,
    Q8_LABEL_DICT,
    SEQUENCE_LEN,
    WINDOW_SIZE,
)
import torch
from torch.utils.data import Dataset

# Order of one-hot columns in the raw .npy file (columns 22:30).
# Standard CullPDB: Col22=G, 23=E, 24=H, 25=T, 26=I, 27=L, 28=S, 29=B.
RAW_Q8_COLUMN_ORDER = ["G", "E", "H", "T", "I", "L", "S", "B"]

# Precompute: raw column index -> canonical index (Q8_LABEL_DICT order)
_RAW_TO_CANONICAL = np.array(
    [Q8_LABEL_DICT[RAW_Q8_COLUMN_ORDER[r]] for r in range(NUM_CLASSES)]
)


def _remap_labels_to_canonical(raw_labels: np.ndarray) -> np.ndarray:
    """
    Remap raw one-hot labels (file column order) to canonical order.
    Canonical: H=0, E=1, L=2, T=3, S=4, G=5, B=6, I=7.
    """
    raw_indices = np.argmax(raw_labels, axis=-1)
    canon_indices = _RAW_TO_CANONICAL[raw_indices]
    return np.eye(NUM_CLASSES, dtype=np.float32)[canon_indices]


def load_raw_data(filename: str):
    try:
        path = os.path.join(DATA_PATH, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(f"{filename} not found in {DATA_PATH}")

        data = np.load(path, allow_pickle=True)
        print(f"[INFO] Loaded: {filename} | Shape: {getattr(data, 'shape', 'unknown')}")
        return data

    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        raise


def _to_sequence_tensor(array: np.ndarray) -> np.ndarray:
    """
    Convert raw array into (num_proteins, SEQUENCE_LEN, num_columns).
    Supports common flattened format: (num_proteins, SEQUENCE_LEN * num_columns).
    """
    if array.ndim == 3:
        if array.shape[1] != SEQUENCE_LEN:
            raise ValueError(
                f"Expected sequence length {SEQUENCE_LEN}, got shape={array.shape}"
            )
        return array

    if array.ndim == 2:
        total_cols = array.shape[1]
        if total_cols % SEQUENCE_LEN != 0:
            raise ValueError(
                "Cannot reshape flattened data into sequences. "
                f"shape={array.shape}, SEQUENCE_LEN={SEQUENCE_LEN}"
            )
        num_columns = total_cols // SEQUENCE_LEN
        return array.reshape(array.shape[0], SEQUENCE_LEN, num_columns)

    raise ValueError(
        "Unsupported raw array shape. "
        f"Expected 2D or 3D array, got shape={array.shape}"
    )


def _extract_windows_and_labels(sequence_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build centered sliding windows and aligned one-hot labels from sequence rows.

    Windowing: For each valid residue at `position`, the window is
    padded_features[position : position + WINDOW_SIZE]. The center of the window
    (index half_window) corresponds to the residue at `position`. We extract
    target = padded_labels[position : position + WINDOW_SIZE] — the full window of labels.

    Raw labels are remapped to canonical order (H=0, E=1, L=2, T=3, S=4, G=5, B=6, I=7)
    using RAW_Q8_COLUMN_ORDER and Q8_LABEL_DICT.
    """
    if sequence_array.shape[-1] < 31:
        raise ValueError(
            "Input sequence rows do not contain expected label/mask columns. "
            f"shape={sequence_array.shape}"
        )

    features = sequence_array[..., :NUM_FEATURES]
    labels = sequence_array[..., 22 : 22 + NUM_CLASSES]
    valid_mask = sequence_array[..., 30] == 0

    half_window = WINDOW_SIZE // 2
    windows = []
    targets = []

    for protein_features, protein_labels, protein_valid in zip(features, labels, valid_mask):
        padded_features = np.pad(
            protein_features,
            ((half_window, half_window), (0, 0)),
            mode="constant",
        )
        padded_labels = np.pad(
            protein_labels,
            ((half_window, half_window), (0, 0)),
            mode="constant",
        )

        valid_positions = np.where(protein_valid)[0]
        for position in valid_positions:
            window = padded_features[position : position + WINDOW_SIZE]
            target_window = padded_labels[position : position + WINDOW_SIZE]
            windows.append(window)
            targets.append(target_window)

    if not windows:
        raise ValueError("No valid residue windows were generated from input data.")

    X = np.asarray(windows, dtype=np.float32)
    Y_raw = np.asarray(targets, dtype=np.float32)
    Y = _remap_labels_to_canonical(Y_raw)
    return X, Y


def preprocess_dataset(raw_data):
    """
    Convert raw stored arrays into training windows:
    X shape -> (num_samples, WINDOW_SIZE, NUM_FEATURES)
    Y shape -> (num_samples, WINDOW_SIZE, NUM_CLASSES)
    """
    # Common cases: dict with 'X'/'Y' or 'inputs'/'labels'
    if isinstance(raw_data, dict):
        if "X" in raw_data and "Y" in raw_data:
            X, Y = raw_data["X"], raw_data["Y"]
        elif "inputs" in raw_data and "labels" in raw_data:
            X, Y = raw_data["inputs"], raw_data["labels"]
        else:
            raise KeyError(
                "Unsupported dict structure in raw_data. Expected keys "
                "('X', 'Y') or ('inputs', 'labels')."
            )
    else:
        sequence_array = _to_sequence_tensor(np.asarray(raw_data))
        X, Y = _extract_windows_and_labels(sequence_array)

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Mismatched sample count between X and Y: {X.shape[0]} vs {Y.shape[0]}")

    if X.ndim != 3 or X.shape[1] != WINDOW_SIZE or X.shape[2] != NUM_FEATURES:
        raise ValueError(
            "Expected X to be 3D windows shaped "
            f"(N, {WINDOW_SIZE}, {NUM_FEATURES}), got {X.shape}"
        )

    if Y.ndim != 3 or Y.shape[1] != WINDOW_SIZE or Y.shape[2] != NUM_CLASSES:
        raise ValueError(
            f"Expected Y to be one-hot labels shaped (N, {WINDOW_SIZE}, {NUM_CLASSES}), got {Y.shape}"
        )

    print(f"[INFO] Preprocessed dataset: X={X.shape}, Y={Y.shape}")
    return X, Y


class ProteinDataset(Dataset):
    """
    Dataset returning (window_tensor, one_hot_label_tensor).
    Label dict: H=0, E=1, L=2, T=3, S=4, G=5, B=6, I=7 (matches model output neurons).
    """

    Q8_LABEL_DICT = {"H": 0, "E": 1, "L": 2, "T": 3, "S": 4, "G": 5, "B": 6, "I": 7}

    def __init__(self, X, Y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y, dtype=torch.float32)

        if self.X.shape[0] != self.Y.shape[0]:
            raise ValueError(
                f"X and Y must have same number of samples, got {self.X.shape[0]} and {self.Y.shape[0]}"
            )

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.Y[idx]
 
