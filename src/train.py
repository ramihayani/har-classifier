"""
Trains and compares classical ML models for human activity recognition
on the UCI HAR Dataset, then saves the best-performing model to disk.

Usage:
    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC

from src.data_loader import load_all

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_REGISTRY = {
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "svm": lambda: SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
}


def train_and_evaluate(model_name: str) -> dict:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY)}")

    X_train, y_train, X_test, y_test = load_all()

    model = MODEL_REGISTRY[model_name]()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n{model_name} — accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))

    return {
        "model": model,
        "model_name": model_name,
        "accuracy": accuracy,
        "report": report,
        "feature_names": list(X_train.columns),
    }


def main():
    parser = argparse.ArgumentParser(description="Train HAR classifiers and save the best one.")
    parser.add_argument(
        "--models", nargs="+", default=["random_forest", "svm"], choices=list(MODEL_REGISTRY)
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)

    results = [train_and_evaluate(name) for name in args.models]
    best = max(results, key=lambda r: r["accuracy"])

    joblib.dump(best["model"], MODELS_DIR / "best_model.joblib")
    joblib.dump(best["feature_names"], MODELS_DIR / "feature_names.joblib")

    summary = {r["model_name"]: r["accuracy"] for r in results}
    summary["best_model"] = best["model_name"]
    with open(MODELS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest model: {best['model_name']} ({best['accuracy']:.4f} accuracy)")
    print(f"Saved to {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
