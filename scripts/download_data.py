"""
Downloads and extracts the UCI HAR Dataset into data/UCI HAR Dataset/.

Usage:
    python scripts/download_data.py
"""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

# Two known-good mirrors for this dataset; tried in order.
DATASET_URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://d396qusza40orc.cloudfront.net/getdata%2Fprojectfiles%2FUCI%20HAR%20Dataset.zip",
]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _download(url: str) -> bytes:
    print(f"Downloading dataset from {url} ...")
    with urlopen(url, timeout=30) as response:
        return response.read()


def main():
    DATA_DIR.mkdir(exist_ok=True)

    data = None
    for url in DATASET_URLS:
        try:
            data = _download(url)
            break
        except Exception as e:
            print(f"  Failed ({e}), trying next mirror...")

    if data is None:
        raise RuntimeError(
            "Could not download the dataset from any known mirror. "
            "Download it manually from "
            "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones "
            "and extract it into data/UCI HAR Dataset/"
        )

    print("Extracting...")
    with zipfile.ZipFile(io.BytesIO(data)) as outer_zip:
        names = outer_zip.namelist()
        inner_zip_name = next((n for n in names if n.endswith(".zip")), None)
        if inner_zip_name:
            # Some mirrors nest "UCI HAR Dataset.zip" inside the outer archive.
            with outer_zip.open(inner_zip_name) as inner_file:
                with zipfile.ZipFile(io.BytesIO(inner_file.read())) as inner_zip:
                    inner_zip.extractall(DATA_DIR)
        else:
            outer_zip.extractall(DATA_DIR)

    print(f"Done. Dataset extracted to {DATA_DIR / 'UCI HAR Dataset'}")


if __name__ == "__main__":
    main()
