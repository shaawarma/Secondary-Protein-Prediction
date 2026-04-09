"""
Hybrid CNN + BiLSTM + Attention for fixed-length windowed PSSM inputs.

Input: (batch, window_size, num_features)
Uses 1D convolutions for local motifs, then a bidirectional LSTM over the sequence.
An attention mechanism weights relevant residues across the time dimension.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import DROPOUT, NUM_CLASSES, NUM_FEATURES, WINDOW_SIZE


class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(
        self,
        lstm_output: torch.Tensor,
        lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        lstm_output: (B, L, H)
        lengths: (B,)
        """
        # (B, L, 1)
        attn_weights = self.attention(lstm_output)
        
        # Mask out padded parts before softmax
        if lengths is not None:
            batch_size, max_len, _ = lstm_output.size()
            idx = torch.arange(max_len, device=lstm_output.device).unsqueeze(0).expand(batch_size, max_len)
            mask = idx >= lengths.unsqueeze(1)
            attn_weights.masked_fill_(mask.unsqueeze(-1), float('-inf'))

        soft_attn_weights = F.softmax(attn_weights, dim=1)  # (B, L, 1)
        context = soft_attn_weights * lstm_output  # (B, L, H) point-wise weighting
        return context, soft_attn_weights


class CNN_BiLSTM_Attention(nn.Module):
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
        
        self.attention = Attention(2 * lstm_hidden)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * lstm_hidden, num_classes)
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, W, F)
            lengths: optional (B,) CPU or device int64 length per sample before padding.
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
        
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            lstm_out,
            batch_first=True,
            total_length=seq_len
        )
        
        # Pass to attention
        context, _ = self.attention(lstm_out, lengths)
        
        return self.classifier(context)
