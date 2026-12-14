import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

from hfo.data import ROOT

URL = "https://ndownloader.figshare.com/files/51412736"
MD5 = "cdf392d5f92ba106b1f6794844147109"
OUT = ROOT / "data" / "raw" / "falach"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "ieeg_ieds_bids_final.zip"
    if not archive.exists() or md5(archive) != MD5:
        print(f"downloading {URL} (272 MB)")
        urllib.request.urlretrieve(URL, archive)
    if md5(archive) != MD5:
        raise SystemExit(f"MD5 mismatch for {archive}")
    with zipfile.ZipFile(archive) as z:
        z.extractall(args.out)
    edf = sorted(args.out.rglob("*_ieeg.edf"))
    print(f"{len(edf)} EDF files in {args.out}")


if __name__ == "__main__":
    main()
