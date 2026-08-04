"""
Loads the UCI HAR Dataset from disk.

The dataset already provides 561 pre-engineered features per time window
(mean, std, correlations, FFT-based measures, etc.), extracted from raw
accelerometer and gyroscope signals sampled at 50Hz using a sliding window
of 2.56s with 50% overlap. We load these directly rather than re-deriving
them from the raw inertial signal files.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "UCI HAR Dataset"

ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


def _load_feature_names() -> list[str]:
    features = pd.read_csv(
        DATA_DIR / "features.txt", sep=r"\s+", header=None, names=["idx", "name"]
    )
    # Feature names in this dataset aren't guaranteed unique (e.g. multiple
    # "fBodyAcc-bandsEnergy()-1,8" style entries); de-duplicate so they can
    # be used as DataFrame columns.
    seen: dict[str, int] = {}
    names = []
    for name in features["name"]:
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return names


def load_split(split: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the train or test split.

    Args:
        split: "train" or "test"

    Returns:
        (X, y) where X is a DataFrame of 561 features and y is a Series of
        activity label strings.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    feature_names = _load_feature_names()
    X = pd.read_csv(
        DATA_DIR / split / f"X_{split}.txt", sep=r"\s+", header=None, names=feature_names
    )
    y_raw = pd.read_csv(DATA_DIR / split / f"y_{split}.txt", header=None, names=["label"])
    y = y_raw["label"].map(ACTIVITY_LABELS)
    return X, y


def load_all() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    return X_train, y_train, X_test, y_test
