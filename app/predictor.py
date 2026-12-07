from pathlib import Path
from functools import lru_cache
import json
import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found.")

    if not METADATA_PATH.exists():
        raise FileNotFoundError("Model metadata not found.")

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


def prepare_transaction(transaction):

    model, metadata = load_model()

    features = metadata["features"]
    medians = metadata["medians"]

    row = {}

    for feature in features:

        value = transaction.get(
            feature,
            medians[feature]
        )

        try:
            value = float(value)

            if not pd.notna(value) or value in (float("inf"), float("-inf")):
                raise ValueError

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numerical value for {feature}"
            )

        row[feature] = value

    return pd.DataFrame([row], columns=features)


def predict_transaction(transaction):

    model, metadata = load_model()

    data = prepare_transaction(transaction)

    probability = float(
        model.predict_proba(data)[0][1]
    )

    threshold = metadata.get("threshold", 0.5)

    prediction = int(probability >= threshold)

    return {
        "prediction": prediction,
        "result": (
            "Potential Fraud"
            if prediction == 1
            else "Likely Legitimate"
        ),
        "fraud_probability": round(probability, 4),
        "model": metadata["model_name"]
    }