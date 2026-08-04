import pandas as pd

from src.data_loader import ACTIVITY_LABELS, load_split


def test_train_split_shape():
    X, y = load_split("train")
    assert X.shape == (7352, 561)
    assert len(y) == 7352


def test_test_split_shape():
    X, y = load_split("test")
    assert X.shape == (2947, 561)
    assert len(y) == 2947


def test_labels_are_valid_activities():
    _, y = load_split("test")
    assert set(y.unique()).issubset(set(ACTIVITY_LABELS.values()))


def test_no_missing_values():
    X, y = load_split("train")
    assert not X.isnull().values.any()
    assert not y.isnull().any()


def test_invalid_split_raises():
    try:
        load_split("validation")
        assert False, "expected ValueError"
    except ValueError:
        pass
