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

from hfo.data import get_split
from hfo.models import build_model
from hfo.preprocess import PROCESSED_DIR, load_processed
from hfo.train import RUNS_DIR, pick_device, plot_curves

DEFAULTS = {
    "name": "ae1d",
    "band": "hfo",
    "model_args": {"channels": [16, 32, 64, 64], "kernel_size": 7, "latent": 32},
    "epochs": 40,
    "batch_size": 64,
    "lr": 1e-3,
    "patience": 6,
    "val_fold": 0,
    "seed": 0,
}


def reconstruct(net: nn.Module, X: np.ndarray, device, batch_size: int = 512) -> tuple:
    T = torch.from_numpy(X[:, None].astype(np.float32))
    net.eval()
    recon, latent = [], []
    with torch.no_grad():
        for i in range(0, len(T), batch_size):
            r, z = net(T[i : i + batch_size].to(device))
            recon.append(r[:, 0].cpu().numpy())
            latent.append(z.cpu().numpy())
    recon, latent = np.concatenate(recon), np.concatenate(latent)
    return recon, latent, ((recon - X) ** 2).mean(axis=1)


def fit(cfg: dict, X_train: np.ndarray, X_val: np.ndarray, device) -> tuple:
    torch.manual_seed(cfg["seed"])
    T = torch.from_numpy(X_train[:, None].astype(np.float32))
    net = build_model("ae1d", length=X_train.shape[1], **cfg["model_args"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()
    history, best = [], {"loss": np.inf, "epoch": 0, "state": None}
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        total = 0.0
        perm = torch.randperm(len(T))
        for i in range(0, len(perm), cfg["batch_size"]):
            batch = T[perm[i : i + cfg["batch_size"]]].to(device)
            loss = loss_fn(net(batch)[0], batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        val_loss = float(reconstruct(net, X_val, device)[2].mean())
        history.append({"epoch": epoch, "train_loss": total / len(T), "val_loss": val_loss})
        if val_loss < best["loss"]:
            best = {"loss": val_loss, "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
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
    _, latent, error = reconstruct(net, X, device)

    out = Path(out_dir) / f"{cfg['name']}_{cfg['band']}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {**cfg, "device": str(device)}
    (out / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    history.to_csv(out / "history.csv", index=False)
    np.save(out / "latent.npy", latent)
    meta[["recording", "patient", "label", "set", "fold"]].assign(error=error).to_csv(
        out / "windows.csv", index=False
    )
    summary = {
        "n_train": int((dev & ~val).sum()),
        "n_val": int(val.sum()),
        "best_epoch": int(best_epoch),
        "val_mse": float(error[val].mean()),
        "wall_time_s": round(wall_time, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(net.state_dict(), out / "best.pt")
    plot_curves(history, out / "curves.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", default=DEFAULTS["band"])
    parser.add_argument("--latent", type=int, default=DEFAULTS["model_args"]["latent"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    cfg = {
        "band": args.band,
        "epochs": args.epochs,
        "model_args": {**DEFAULTS["model_args"], "latent": args.latent},
    }
    out = run(cfg, args.out_dir, args.processed_dir)
    summary = json.loads((out / "metrics.json").read_text())
    print(
        f"{out.name}: val MSE {summary['val_mse']:.3f}, best epoch {summary['best_epoch']}, "
        f"{summary['wall_time_s']} s"
    )


if __name__ == "__main__":
    main()
