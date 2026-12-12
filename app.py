import itertools
import json
import math
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

WEIGHTS_PATH = Path(__file__).resolve().parent / "artifacts" / "model_weights.json"
ZERO_COLS = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}

app = Flask(__name__)
_weights = None


def get_weights():
    global _weights
    if _weights is None:
        with open(WEIGHTS_PATH, encoding="utf-8") as f:
            _weights = json.load(f)
    return _weights


def _eval_tree(tree, x):
    node = 0
    left = tree["left"]
    right = tree["right"]
    feat = tree["feat"]
    thresh = tree["thresh"]
    while left[node] != -1:
        if x[feat[node]] <= thresh[node]:
            node = left[node]
        else:
            node = right[node]
    return tree["val"][node]


def _predict_rf_prob(trees, X):
    out = np.zeros(len(X), dtype=float)
    for i, x in enumerate(X):
        p = 0.0
        for tree in trees:
            val = _eval_tree(tree, x)
            total = val[0] + val[1]
            p += val[1] / total if total > 0 else 0.0
        out[i] = p / len(trees)
    return out


def _predict_gb_prob(trees, lr, init_val, X):
    out = np.zeros(len(X), dtype=float)
    for i, x in enumerate(X):
        raw = init_val + lr * sum(_eval_tree(tree, x)[0] for tree in trees)
        out[i] = 1.0 / (1.0 + math.exp(-raw))
    return out


def _predict_svc_prob(svc, X):
    sv = np.asarray(svc["sv"], dtype=float)
    coef = np.asarray(svc["coef"], dtype=float)
    diff = X[:, None, :] - sv[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    k = np.exp(-svc["gamma"] * sq_dist)
    dec = k @ coef + svc["intercept"]
    fapb = dec * svc["probA"] + svc["probB"]
    return 1.0 / (1.0 + np.exp(fapb))


def _predict_catboost_prob(cb, meta_X):
    out = np.zeros(len(meta_X), dtype=float)
    for i, row in enumerate(meta_X):
        raw = cb["bias"]
        for tree in cb["trees"]:
            idx = 0
            # CatBoost oblivious tree splits are ordered LSB -> MSB in leaf indexing
            for bit, sp in enumerate(tree["splits"]):
                if row[sp["float_feature_index"]] > sp["border"]:
                    idx |= 1 << bit
            raw += tree["leaves"][idx]
        raw *= cb["scale"]
        out[i] = 1.0 / (1.0 + math.exp(-raw))
    return out


def predict_stacked_prob(weights, X_scaled):
    p_rf = _predict_rf_prob(weights["rf"], X_scaled)
    p_gb = _predict_gb_prob(weights["gb"], weights["gb_lr"], weights["gb_init"], X_scaled)
    p_svc = _predict_svc_prob(weights["svc"], X_scaled)
    meta_X = np.column_stack([p_rf, p_gb, p_svc])
    return _predict_catboost_prob(weights["cb"], meta_X)


def compute_shap_values(weights, x_scaled):
    bg = np.asarray(weights["background"], dtype=float)
    n = len(x_scaled)
    cache = {}

    for combo in itertools.product((0, 1), repeat=n):
        batch = bg.copy()
        for j, keep in enumerate(combo):
            if keep:
                batch[:, j] = x_scaled[j]
        cache[combo] = float(np.mean(predict_stacked_prob(weights, batch)))

    shap_vals = np.zeros(n, dtype=float)
    fact_n = math.factorial(n)
    for i in range(n):
        for combo, val_without in cache.items():
            if combo[i] == 1:
                continue
            with_i = list(combo)
            with_i[i] = 1
            s = sum(combo)
            weight = (math.factorial(s) * math.factorial(n - s - 1)) / fact_n
            shap_vals[i] += weight * (cache[tuple(with_i)] - val_without)

    return shap_vals


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form
    weights = get_weights()
    features = weights["selected_features"]

    try:
        raw_values = [float(payload[feat]) for feat in features]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please enter valid numeric values for all fields."}), 400

    imputed = np.array(
        [
            float(weights["medians"][feat]) if (feat in ZERO_COLS and val == 0) else val
            for feat, val in zip(features, raw_values)
        ],
        dtype=float,
    )

    mean = np.asarray(weights["scaler_mean"], dtype=float)
    scale = np.asarray(weights["scaler_scale"], dtype=float)
    row_scaled = (imputed - mean) / scale

    prob_diabetic = float(predict_stacked_prob(weights, row_scaled.reshape(1, -1))[0])
    pred_class = int(prob_diabetic >= 0.5)

    shap_vals = compute_shap_values(weights, row_scaled)
    contributions = [
        {
            "feature": features[i],
            "value": float(raw_values[i]),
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
