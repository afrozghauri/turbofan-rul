"""Download NASA C-MAPSS and put the text files in data/raw/CMAPSSData/.

    python scripts/download_data.py              # real data
    python scripts/download_data.py --synthetic  # fake data in the same format (offline demo)

If the automatic download fails (NASA moves this file every few years), get it
manually from either source below and unzip so that
data/raw/CMAPSSData/train_FD001.txt exists:

  * NASA Prognostics Data Repository:
      https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
      ("Turbofan Engine Degradation Simulation")
  * Kaggle mirror: search "NASA CMAPSS" (e.g. behrad3d/nasa-cmaps)
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "CMAPSSData"
# official NASA PCoE link (returned "Access Denied" in Dec 2026)
OFFICIAL_ZIP = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
# GitHub mirror of the same text files (checked: identical row counts, engine counts and RUL values)
MIRROR_RAW = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/{name}"
NEEDED = [f"{kind}_FD00{i}.txt" for i in range(1, 5) for kind in ("train", "test", "RUL")]


def extract_txt_files(zip_bytes: bytes, target: Path) -> int:
    """The NASA archive contains another zip inside it, so search recursively."""
    count = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if name.lower().endswith(".zip"):
                count += extract_txt_files(zf.read(info), target)
            elif name in NEEDED:
                with zf.open(info) as src, open(target / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                count += 1
    return count


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _complete() -> bool:
    return all((TARGET / f).exists() for f in NEEDED)


def download() -> bool:
    TARGET.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading official NASA archive ...\n  {OFFICIAL_ZIP}")
        n = extract_txt_files(_get(OFFICIAL_ZIP), TARGET)
        print(f"  extracted {n} files")
    except Exception as exc:  # noqa: BLE001
        print(f"  failed: {exc}")
    if _complete():
        return True

    print("Falling back to the GitHub mirror ...")
    try:
        for name in NEEDED:
            if not (TARGET / name).exists():
                (TARGET / name).write_bytes(_get(MIRROR_RAW.format(name=name)))
                print(f"  {name}")
    except Exception as exc:  # noqa: BLE001
        print(f"  failed: {exc}")
    return _complete()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true", help="write a small fake dataset instead")
    args = p.parse_args()

    if args.synthetic:
        sys.path.insert(0, str(ROOT / "src"))
        from rul.synthetic import make_synthetic_subset

        make_synthetic_subset(TARGET, "FD001", n_train=80, n_test=40, n_conditions=1, seed=0)
        make_synthetic_subset(TARGET, "FD002", n_train=80, n_test=40, n_conditions=6, seed=1)
        print(f"Synthetic FD001/FD002 written to {TARGET}  (for testing only - do not report these results)")
        return

    if all((TARGET / f).exists() for f in NEEDED):
        print(f"Data already present in {TARGET}")
        return
    if not download():
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
