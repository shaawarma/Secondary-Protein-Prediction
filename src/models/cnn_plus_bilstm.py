"""
Hybrid CNN + BiLSTM for fixed-length windowed PSSM inputs (same pipeline as WindowCNN).

Input: (batch, window_size, num_features) — aligned with ProteinDataset.
Uses 1D convolutions for local motifs, then a bidirectional LSTM over the convolved
sequence. For equal-length windows, lengths default to the full temporal size;
pack_padded_sequence is used when per-sample lengths are provided (e.g. future masking).
"""

import torch
import torch.nn as nn

from src.config import DROPOUT, NUM_CLASSES, NUM_FEATURES, WINDOW_SIZE


class CNN_BiLSTM(nn.Module):
    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        window_size: int = WINDOW_SIZE,
        dropout: float = DROPOUT,
        conv_out_channels: tuple[int, int] = (64, 128),
        lstm_hidden: int = 64,
        lstm_num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        c1, c2 = conv_out_channels

        self.conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=c1,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=c1,
            out_channels=c2,
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        lstm_dropout = 0.0 if lstm_num_layers == 1 else dropout
        self.lstm = nn.LSTM(
            input_size=c2,
            hidden_size=lstm_hidden,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.classifier = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, W, F)
            lengths: optional (B,) CPU or device int64 length per sample before padding.
                     If None, all samples use full width W after conv (fixed windows).
        Returns:
            logits: (B, num_classes)
        """
        # (B, W, F) -> (B, F, W)
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))  # (B, C, L), L == W with padding=1
        x = x.permute(0, 2, 1)  # (B, L, C)

        batch_size, seq_len, _ = x.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long,
                device=x.device,
            )
        else:
            lengths = lengths.to(device=x.device)
            lengths = torch.clamp(lengths, min=1, max=seq_len)

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        # h_n: (num_layers * 2, B, H) — last layer forward at -2, backward at -1
        h_forward = h_n[-2]
        h_backward = h_n[-1]
        h = torch.cat([h_forward, h_backward], dim=1)
        h = self.dropout(h)
        return self.classifier(h)
