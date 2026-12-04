from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.data import ZERO_COLS
from src.explain import get_patient_shap_values

BUNDLE_PATH = Path(__file__).resolve().parent / "artifacts" / "diabetes_bundle.joblib"

app = Flask(__name__)
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(BUNDLE_PATH)
    return _bundle


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form
    bundle = get_bundle()
    features = bundle["selected_features"]

    try:
        raw_values = {feat: float(payload[feat]) for feat in features}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please enter valid numeric values for all fields."}), 400

    row = pd.DataFrame([raw_values], columns=features)
    for col in ZERO_COLS:
        if col in row.columns:
            row[col] = row[col].replace(0, np.nan)
    row = row.fillna(bundle["medians"])

    row_scaled = bundle["scaler"].transform(row)
    probs = bundle["model"].predict_proba(row_scaled)[0]
    prob_diabetic = float(probs[1])
    pred_class = int(prob_diabetic >= 0.5)

    shap_vals = get_patient_shap_values(bundle["model"], bundle["background"], row_scaled[0])
    contributions = [
        {
            "feature": features[i],
            "value": float(raw_values[features[i]]),
            "shap_value": float(shap_vals[i]),
        }
        for i in range(len(features))
    ]

    return jsonify(
        {
            "prediction": pred_class,
            "label": "Diabetic" if pred_class == 1 else "Non-Diabetic",
            "probability_diabetic": round(prob_diabetic * 100, 2),
            "contributions": contributions,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
