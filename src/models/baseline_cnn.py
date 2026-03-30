"""Baseline 1D CNN for windowed PSSM inputs (Q8 secondary structure)."""

import torch
import torch.nn as nn

from src.config import DROPOUT, NUM_CLASSES, NUM_FEATURES, WINDOW_SIZE


class CNN(nn.Module):
    """
    Local motif extractor + global max-pool + linear classifier.
    Input: (batch, window_size, num_features); output: (batch, num_classes).
    """

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        window_size: int = WINDOW_SIZE,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.window_size = window_size

        self.conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # (B, W, F) -> (B, F, W)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.global_pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)
