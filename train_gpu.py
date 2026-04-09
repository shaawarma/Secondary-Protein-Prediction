"""Train on CUDA GPU with session-scoped logging and evaluation artifacts."""

import torch

from src.trainer.trainer import train

_PROMPT = "Select model to train: (1 for baseline_cnn, 2 for cnn_plus_bilstm, 3 for cnn_bilstm_attention): "


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. train_gpu.py requires a GPU and a CUDA-enabled PyTorch build."
        )
    model_choice = input(_PROMPT).strip()
    device = torch.device("cuda")
    train(
        device=device,
        resource_tag="gpu",
        model_choice=model_choice,
    )
