"""Download the Kaggle dataset and copy its CSV files into data/raw/.

Requires a Kaggle API token: put kaggle.json into %USERPROFILE%\\.kaggle\\ (Windows)
or ~/.kaggle/ (macOS/Linux), or set KAGGLE_USERNAME and KAGGLE_KEY.

    pip install kagglehub
    python scripts/download_data.py
"""
import shutil
import sys
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"
DATASET = "nadyinky/sephora-products-and-skincare-reviews"


def main() -> int:
    src = Path(kagglehub.dataset_download(DATASET))
    csvs = sorted(src.rglob("*.csv"))
    if not csvs:
        print(f"В датасете не найдено CSV: {src}")
        return 1
    DEST.mkdir(parents=True, exist_ok=True)
    for path in csvs:
        shutil.copy2(path, DEST / path.name)
        print(f"скопировано: {path.name}")
    print(f"Готово: {len(csvs)} файлов в {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
