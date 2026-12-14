import argparse
import copy
import itertools
from pathlib import Path

import yaml


def grid(base: dict, lrs, dropouts, widths) -> list[dict]:
    out = []
    for lr, dropout, width in itertools.product(lrs, dropouts, widths):
        cfg = copy.deepcopy(base)
        cfg["lr"] = lr
        cfg["model_args"]["dropout"] = dropout
        cfg["model_args"]["channels"] = [
            max(1, round(c * width)) for c in base["model_args"]["channels"]
        ]
        cfg["name"] = f"{base['name']}_lr{lr:g}_do{dropout:g}_w{width:g}"
        out.append(cfg)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--lr", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    parser.add_argument("--dropout", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    parser.add_argument("--width", type=float, nargs="+", default=[0.5, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("configs/grid"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.configs:
        base = yaml.safe_load(path.read_text())
        base.setdefault("name", path.stem)
        for cfg in grid(base, args.lr, args.dropout, args.width):
            target = args.out / f"{cfg['name']}.yaml"
            target.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(target)


if __name__ == "__main__":
    main()
