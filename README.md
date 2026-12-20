# Cardiac ML Project

A standalone heart disease classification project that trains and compares Logistic Regression, K-Nearest Neighbors, and Random Forest models.

## Features

- Downloads a 303-row heart disease dataset on first run
- Validates the expected CSV schema
- Uses an 80/20 stratified train-test split
- Tunes KNN neighbors with five-fold cross-validation
- Evaluates accuracy, precision, recall, F1, and ROC AUC
- Saves the best model and visual evaluation results
- Provides a command-line prediction interface

## Project Structure

```text
cardiac-ml-project/
  src/
    train.py
    predict.py
  tests/
    test_train.py
  requirements.txt
```

## Requirements

- Python 3.10 or newer

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train

Download the dataset and train all models:

```bash
python src/train.py --download
```

Use an existing local dataset:

```bash
python src/train.py --data data/heart.csv --output outputs
```

The CSV must contain these columns:

```text
age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target
```

The target column must contain binary values: `0` for no disease and `1` for disease.

Training writes:

- `outputs/heart_disease_model.joblib`
- `outputs/metrics.json`
- `outputs/confusion_matrix.png`

## Predict

Pass the 13 patient values positionally:

```bash
python src/predict.py 63 1 3 145 233 1 0 150 0 2.3 0 0 1
```

Or pass a JSON object:

```bash
python src/predict.py --json '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
```

The result contains the predicted class and estimated probability of heart disease.

## Test

```bash
python -m pytest -q
```

## Dataset

The default download source is a public copy of the UCI Heart Disease dataset hosted in the `opensaludlab/ciencia_datos` repository. This project also accepts the same schema from another local CSV file.
