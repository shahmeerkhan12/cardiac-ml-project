import pandas as pd
import pytest

from src.train import EXPECTED_COLUMNS, build_models, evaluate_model, load_data


def test_load_data_rejects_missing_columns(tmp_path):
    data = tmp_path / "heart.csv"
    pd.DataFrame({"age": [63]}).to_csv(data, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_data(data)


def test_load_data_rejects_missing_values(tmp_path):
    data = tmp_path / "heart.csv"
    frame = pd.DataFrame(
        [[None] * (len(EXPECTED_COLUMNS) - 1) + [0]],
        columns=EXPECTED_COLUMNS,
    )
    frame.to_csv(data, index=False)
    with pytest.raises(ValueError, match="missing values"):
        load_data(data)


def test_models_return_valid_metrics():
    features = pd.DataFrame(
        {
            "age": [63, 37, 41, 56],
            "sex": [1, 1, 0, 1],
            "cp": [3, 2, 1, 1],
            "trestbps": [145, 130, 130, 120],
            "chol": [233, 250, 204, 236],
            "fbs": [1, 0, 0, 0],
            "restecg": [0, 1, 0, 1],
            "thalach": [150, 187, 172, 178],
            "exang": [0, 0, 0, 0],
            "oldpeak": [2.3, 3.5, 1.4, 0.8],
            "slope": [0, 0, 2, 2],
            "ca": [0, 0, 0, 0],
            "thal": [1, 2, 2, 2],
        }
    )
    target = pd.Series([1, 1, 0, 0])
    model = build_models()["random_forest"]
    model.fit(features, target)
    metrics = evaluate_model(model, features, target)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())
