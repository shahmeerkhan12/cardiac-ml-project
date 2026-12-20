import argparse
import json

import joblib
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Predict heart disease from patient measurements")
    parser.add_argument("values", nargs="*", help="Age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal")
    parser.add_argument("--json", dest="json_input")
    parser.add_argument("--model", default="outputs/heart_disease_model.joblib")
    return parser.parse_args()


def main():
    args = parse_args()
    columns = [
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
    ]

    if args.json_input:
        values = json.loads(args.json_input)
        row = values
    elif len(args.values) == len(columns):
        row = dict(zip(columns, map(float, args.values)))
    else:
        raise SystemExit(f"Provide {len(columns)} positional values or --json")

    frame = pd.DataFrame([row], columns=columns)
    model = joblib.load(args.model)
    prediction = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0, 1])
    print(json.dumps({"prediction": prediction, "disease_probability": probability}, indent=2))


if __name__ == "__main__":
    main()
