"""Download the UCLA part of the Omni-iEEG HFO data.

Sources (public Hugging Face datasets, no token needed):
    Omni-iEEG/Omni-iEEG                 derivatives/hfo_annotation/{train,test}/<edf>.parquet
                                        (labelled candidates: 2 s windows at 1 kHz)
                                        derivatives/datasplit/final_split.csv
    Dadaism6/Omni-iEEG-Raw-Event-EDF    <edf>.edf (raw recordings at 2 kHz, with --edf)

UCLA recordings are the files named ``Pt*`` (15) and ``sub-UCLA*`` (19).

Usage:
    python scripts/download_data.py            # annotations + split file (about 350 MB)
    python scripts/download_data.py --edf      # also the raw EDF recordings (about 7 GB)
    python scripts/download_data.py --check    # only print the label counts of downloaded files
"""

import argparse
import re
from pathlib import Path

ANNOT_REPO = "Omni-iEEG/Omni-iEEG"
EDF_REPO = "Dadaism6/Omni-iEEG-Raw-Event-EDF"
ANNOT_DIR = "derivatives/hfo_annotation/"
SPLIT_FILE = "derivatives/datasplit/final_split.csv"
UCLA = re.compile(r"^(Pt\d+_|sub-UCLA\d+_)")

# Counts from the project proposal (UCLA, before cleaning)
EXPECTED = {
    "recordings": 34,
    "candidates": 27_589,
    "artefact": 5_549,
    "hfo": 6_748,
    "hfo_spike": 15_292,
}


def is_ucla(path: str) -> bool:
    return bool(UCLA.match(Path(path).name))


def ucla_files(repo: str, prefix: str, suffix: str) -> list[str]:
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(suffix) and is_ucla(f))


def download(repo: str, files: list[str], out: Path) -> None:
    from huggingface_hub import snapshot_download

    print(f"{repo}: {len(files)} files -> {out}")
    snapshot_download(repo, repo_type="dataset", allow_patterns=files, local_dir=out)


def check(out: Path) -> None:
    import pandas as pd

    paths = sorted((out / ANNOT_DIR).glob("*/*.parquet"))
    paths = [p for p in paths if is_ucla(p.name)]
    cols = ["artifact", "spike", "detector"]
    df = pd.concat(
        [pd.read_parquet(p, columns=cols).assign(split=p.parent.name, file=p.name) for p in paths]
    )
    # In these files artifact = 1 means a real HFO, artifact = 0 an artefact.
    counts = {
        "recordings": df.file.nunique(),
        "candidates": len(df),
        "artefact": int((df.artifact == 0).sum()),
        "hfo": int(((df.artifact == 1) & (df.spike == 0)).sum()),
        "hfo_spike": int(((df.artifact == 1) & (df.spike == 1)).sum()),
    }
    print(f"\n{'':<12}{'found':>10}{'proposal':>10}")
    for k, v in counts.items():
        flag = "" if v == EXPECTED[k] else "  <- differs"
        print(f"{k:<12}{v:>10,}{EXPECTED[k]:>10,}{flag}")
    print(f"invalid (artifact=0, spike=1): {int(((df.artifact == 0) & (df.spike == 1)).sum())}")
    print(
        "\nper split:\n"
        + df.groupby("split").agg(files=("file", "nunique"), rows=("file", "size")).to_string()
    )
    print("\nper detector:\n" + df.detector.value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("data/raw/omni-ieeg"))
    parser.add_argument("--edf", action="store_true", help="also download the raw 2 kHz EDF files")
    parser.add_argument("--check", action="store_true", help="only print counts, no download")
    args = parser.parse_args()

    if not args.check:
        annot = ucla_files(ANNOT_REPO, ANNOT_DIR, ".parquet")
        download(ANNOT_REPO, [*annot, SPLIT_FILE], args.out)
        if args.edf:
            edf = ucla_files(EDF_REPO, "", ".edf")
            download(EDF_REPO, edf, args.out / "edf")
    check(args.out)


if __name__ == "__main__":
    main()
