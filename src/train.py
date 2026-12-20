import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA_URL = "https://raw.githubusercontent.com/opensaludlab/ciencia_datos/6b96e2ae1470d6ddfa94ac11dbc64eb5993b0d82/modulo4/heart.csv"
TARGET_COLUMN = "target"
EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def download_data(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(DEFAULT_DATA_URL, destination)


def load_data(data_path):
    frame = pd.read_csv(data_path)
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    if frame[EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("The dataset contains missing values")
    if not set(frame[TARGET_COLUMN].dropna().unique()).issubset({0, 1}):
        raise ValueError("The target column must contain only 0 and 1")
    return frame


def build_models():
    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", KNeighborsClassifier()),
            ]
        ),
        "random_forest": RandomForestClassifier(random_state=42),
    }


def evaluate_model(model, features_test, target_test):
    predictions = model.predict(features_test)
    probabilities = model.predict_proba(features_test)[:, 1]
    return {
        "accuracy": accuracy_score(target_test, predictions),
        "precision": precision_score(target_test, predictions),
        "recall": recall_score(target_test, predictions),
        "f1": f1_score(target_test, predictions),
        "roc_auc": roc_auc_score(target_test, probabilities),
    }


def tune_knn(features_train, target_train):
    search = GridSearchCV(
        build_models()["knn"],
        {"model__n_neighbors": range(1, 31)},
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(features_train, target_train)
    return search.best_estimator_


def save_reports(model, features_test, target_test, metrics, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "heart_disease_model.joblib")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    predictions = model.predict(features_test)
    ConfusionMatrixDisplay.from_predictions(target_test, predictions)
    plt.title("Heart Disease Prediction Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Train heart disease prediction models")
    parser.add_argument("--data", type=Path, default=Path("data/heart.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.download or not args.data.exists():
        download_data(args.data)

    frame = load_data(args.data)
    features = frame.drop(columns=[TARGET_COLUMN])
    target = frame[TARGET_COLUMN]

    features_train, features_test, target_train, target_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    models = build_models()
    models["knn"] = tune_knn(features_train, target_train)

    metrics = {}
    for name, model in models.items():
        model.fit(features_train, target_train)
        metrics[name] = evaluate_model(model, features_test, target_test)

    best_name = max(metrics, key=lambda name: metrics[name]["accuracy"])
    best_model = models[best_name]
    save_reports(best_model, features_test, target_test, metrics, args.output)

    print(json.dumps({"best_model": best_name, "models": metrics}, indent=2))


if __name__ == "__main__":
    main()
