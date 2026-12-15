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


class CNN1D(nn.Module):
    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64, 64),
        first_kernel: int = 31,
        kernel_size: int = 7,
        embedding: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        blocks, c_in = [], 1
        for i, c_out in enumerate(channels):
            k = first_kernel if i == 0 else kernel_size
            blocks += [
                nn.Conv1d(c_in, c_out, k, padding=k // 2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.embedding = nn.Sequential(nn.Linear(c_in, embedding), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding, 1))

    def embed(self, x):
        return self.embedding(self.features(x).mean(dim=-1))

    def forward(self, x):
        z = self.embed(x)
        return self.head(z).squeeze(-1), z


class CNN2D(nn.Module):
    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 3,
        embedding: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.embedding = nn.Sequential(nn.Linear(c_in, embedding), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding, 1))

    def embed(self, x):
        return self.embedding(self.features(x).mean(dim=(-2, -1)))

    def forward(self, x):
        z = self.embed(x)
        return self.head(z).squeeze(-1), z


class AutoEncoder1D(nn.Module):
    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64, 64),
        kernel_size: int = 7,
        latent: int = 32,
        length: int = 1000,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.length = length
        enc, c_in = [], 1
        for c_out in channels:
            enc += [
                nn.Conv1d(c_in, c_out, kernel_size, padding=pad),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            c_in = c_out
        self.encoder = nn.Sequential(*enc)
        self.shape = (c_in, length // 2 ** len(channels))
        self.to_latent = nn.Linear(c_in * self.shape[1], latent)
        self.from_latent = nn.Linear(latent, c_in * self.shape[1])
        dec = []
        for c_out in [*channels[::-1][1:], channels[0]]:
            dec += [
                nn.Upsample(scale_factor=2),
                nn.Conv1d(c_in, c_out, kernel_size, padding=pad),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
            ]
            c_in = c_out
        dec.append(nn.Conv1d(c_in, 1, kernel_size, padding=pad))
        self.decoder = nn.Sequential(*dec)

    def embed(self, x):
        return self.to_latent(self.encoder(x).flatten(1))

    def forward(self, x):
        z = self.embed(x)
        h = self.decoder(self.from_latent(z).view(-1, *self.shape))
        return nn.functional.interpolate(h, size=self.length, mode="linear"), z


MODELS = {"small_cnn1d": SmallCNN1D, "cnn1d": CNN1D, "cnn2d": CNN2D, "ae1d": AutoEncoder1D}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, not {name!r}")
    return MODELS[name](**kwargs)
