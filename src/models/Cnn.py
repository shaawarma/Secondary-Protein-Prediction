import torch
import torch.nn as nn

from src.config import NUM_FEATURES, NUM_CLASSES, WINDOW_SIZE, DROPOUT


class WindowCNN(nn.Module):
    """
    Pure CNN model operating on sliding PSSM windows.

    Architecture: Conv1d → Conv1d → Global Max Pool → Dropout → Classifier

    Expected input: (batch_size, window_size, num_features)
      - window_size == WINDOW_SIZE from config (17)
      - num_features == NUM_FEATURES from config (21 PSSM dimensions)
    Output: raw logits of shape (batch_size, NUM_CLASSES)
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

        # Pure CNN feature extractor over the window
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
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch_size, window_size, num_features)
        Returns:
            logits: Tensor of shape (batch_size, num_classes)
        """
        # (B, W, F) -> (B, F, W) for Conv1d
        x = x.permute(0, 2, 1)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))  # (B, 128, W)

        # Global max-pool over positions -> (B, 128, 1) then squeeze
        x = self.global_pool(x).squeeze(-1)  # (B, 128)

        x = self.dropout(x)
        logits = self.classifier(x)  # (B, num_classes)

        return logits


