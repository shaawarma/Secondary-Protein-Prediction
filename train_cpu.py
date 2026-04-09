"""Train on CPU with session-scoped logging and evaluation artifacts."""

import torch

from src.trainer.trainer import train

_PROMPT = "Select model to train: (1 for baseline_cnn, 2 for cnn_plus_bilstm, 3 for cnn_bilstm_attention): "


if __name__ == "__main__":
    model_choice = input(_PROMPT).strip()
    device = torch.device("cpu")
    train(
        device=device,
        resource_tag="cpu",
        model_choice=model_choice,
    )
