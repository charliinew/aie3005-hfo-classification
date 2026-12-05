import argparse
from pathlib import Path

import pandas as pd

from hfo.data import DATA_DIR, N_FOLDS, SPLIT_FILE, load_ucla, make_split, save_split


def counts(meta: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return meta.groupby(by).agg(
        recordings=("recording", "nunique"),
        patients=("patient", "nunique"),
        candidates=("label", "size"),
        artefacts=("label", lambda y: int((y == 0).sum())),
        hfo_ratio=("label", "mean"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=SPLIT_FILE)
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    args = parser.parse_args()

    _, meta = load_ucla(args.data_dir)
    split = make_split(meta, n_folds=args.folds)
    save_split(split, args.out)
    print(f"{len(split)} recordings -> {args.out}\n")

    meta = meta.join(split[["set", "fold"]], on="recording")
    pd.options.display.float_format = "{:.2f}".format
    print(counts(meta, ["set"]).loc[["train", "val", "test"]].to_string(), "\n")
    print(counts(meta, ["set", "group"]).to_string(), "\n")
    print(counts(meta[meta["set"] != "test"], ["fold"]).to_string())


if __name__ == "__main__":
    main()
