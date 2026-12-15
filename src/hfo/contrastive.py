from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from hfo.data import get_split
from hfo.models import build_model
from hfo.preprocess import PROCESSED_DIR, load_processed
from hfo.train import RUNS_DIR, embed, pick_device, plot_curves

DEFAULTS = {
    "name": "simclr",
    "band": "hfo",
    "model_args": {"channels": [16, 32, 64, 64], "first_kernel": 31, "kernel_size": 7},
    "embedding": 32,
    "projection": 32,
    "epochs": 120,
    "batch_size": 256,
    "lr": 1e-3,
    "temperature": 0.1,
    "patience": 8,
    "max_shift": 50,
    "scale": 0.2,
    "noise": 0.1,
    "mask": 100,
    "val_fold": 0,
    "seed": 0,
}


class SimCLR(nn.Module):
    def __init__(self, embedding: int = 32, projection: int = 32, **model_args):
        super().__init__()
        self.encoder = build_model("cnn1d", embedding=embedding, dropout=0.0, **model_args)
        self.head = nn.Sequential(
            nn.Linear(embedding, embedding), nn.ReLU(), nn.Linear(embedding, projection)
        )

    def forward(self, x):
        z = self.encoder.embed(x)
        return self.head(z), z


def augment(x: torch.Tensor, cfg: dict, gen: torch.Generator) -> torch.Tensor:
    n, _, length = x.shape
    shift = torch.randint(-cfg["max_shift"], cfg["max_shift"] + 1, (n, 1), generator=gen)
    idx = (torch.arange(length)[None, :] - shift) % length
    x = x.gather(-1, idx[:, None, :])
    sign = torch.randint(0, 2, (n, 1, 1), generator=gen) * 2 - 1
    scale = 1 + (torch.rand(n, 1, 1, generator=gen) * 2 - 1) * cfg["scale"]
    x = x * sign * scale + torch.randn(x.shape, generator=gen) * cfg["noise"]
    start = torch.randint(0, length - cfg["mask"], (n, 1), generator=gen)
    width = torch.randint(0, cfg["mask"] + 1, (n, 1), generator=gen)
    t = torch.arange(length)[None, :]
    hidden = (t >= start) & (t < start + width)
    return x.masked_fill(hidden[:, None, :], 0.0)


def nt_xent(p1: torch.Tensor, p2: torch.Tensor, temperature: float) -> torch.Tensor:
    z = F.normalize(torch.cat([p1, p2]), dim=1)
    sim = z @ z.T / temperature
    n = len(p1)
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(sim, target)


def contrastive_loss(net, X: torch.Tensor, cfg: dict, gen, device) -> torch.Tensor:
    p1, _ = net(augment(X, cfg, gen).to(device))
    p2, _ = net(augment(X, cfg, gen).to(device))
    return nt_xent(p1, p2, cfg["temperature"])


def fit(cfg: dict, X_train: np.ndarray, X_val: np.ndarray, device) -> tuple:
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    T = torch.from_numpy(X_train[:, None].astype(np.float32))
    V = torch.from_numpy(X_val[:, None].astype(np.float32))
    net = SimCLR(cfg["embedding"], cfg["projection"], **cfg["model_args"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    bs = cfg["batch_size"]
    history, best = [], {"loss": np.inf, "epoch": 0, "state": None}
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        total, batches = 0.0, 0
        perm = torch.randperm(len(T), generator=gen)
        for i in range(0, len(perm) - bs + 1, bs):
            loss = contrastive_loss(net, T[perm[i : i + bs]], cfg, gen, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, batches = total + loss.item(), batches + 1
        net.eval()
        val_gen = torch.Generator().manual_seed(cfg["seed"] + 1)
        with torch.no_grad():
            val = [
                contrastive_loss(net, V[i : i + bs], cfg, val_gen, device).item()
                for i in range(0, len(V) - bs + 1, bs)
            ]
        history.append({"epoch": epoch, "train_loss": total / batches, "val_loss": np.mean(val)})
        if history[-1]["val_loss"] < best["loss"]:
            best = {
                "loss": history[-1]["val_loss"],
                "epoch": epoch,
                "state": copy.deepcopy(net.state_dict()),
            }
        elif epoch - best["epoch"] >= cfg["patience"]:
            break
    net.load_state_dict(best["state"])
    return net, pd.DataFrame(history), best["epoch"]


def run(cfg: dict, out_dir=RUNS_DIR, processed_dir=PROCESSED_DIR) -> Path:
    cfg = {**DEFAULTS, **cfg}
    X, meta = load_processed(cfg["band"], processed_dir)
    meta = meta.join(get_split()[["set", "fold"]], on="recording")
    dev = (meta["set"] != "test").to_numpy()
    val = dev & (meta["fold"] == cfg["val_fold"]).fillna(False).to_numpy(dtype=bool)
    device = pick_device()

    start = time.time()
    net, history, best_epoch = fit(cfg, X[dev & ~val], X[val], device)
    wall_time = time.time() - start

    out = Path(out_dir) / f"{cfg['name']}_{cfg['band']}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({**cfg, "device": str(device)}, sort_keys=False)
    )
    history.to_csv(out / "history.csv", index=False)
    np.save(out / "embedding.npy", embed(net.cpu(), X))
    meta[["recording", "patient", "label", "set", "fold"]].to_csv(out / "windows.csv", index=False)
    summary = {
        "n_train": int((dev & ~val).sum()),
        "n_val": int(val.sum()),
        "best_epoch": int(best_epoch),
        "val_loss": float(history["val_loss"].min()),
        "wall_time_s": round(wall_time, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(net.state_dict(), out / "best.pt")
    plot_curves(history, out / "curves.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", default=DEFAULTS["band"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    cfg = {"band": args.band, "epochs": args.epochs, "temperature": args.temperature}
    out = run(cfg, args.out_dir, args.processed_dir)
    summary = json.loads((out / "metrics.json").read_text())
    print(
        f"{out.name}: val loss {summary['val_loss']:.3f}, best epoch {summary['best_epoch']}, "
        f"{summary['wall_time_s']} s"
    )


if __name__ == "__main__":
    main()
