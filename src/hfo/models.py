from __future__ import annotations

from torch import nn


# H06-07 SmallCNN, 1D version with one output logit
class SmallCNN1D(nn.Module):
    def __init__(self, kernel_size: int = 7, channels: int = 16):
        super().__init__()
        pad = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(channels, 2 * channels, kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(2 * channels, 2 * channels, kernel_size, padding=pad),
            nn.ReLU(),
        )
        self.head = nn.Linear(2 * channels, 1)

    def forward(self, x):
        pooled = self.features(x).mean(dim=-1)
        return self.head(pooled).squeeze(-1), pooled


MODELS = {"small_cnn1d": SmallCNN1D}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, not {name!r}")
    return MODELS[name](**kwargs)
