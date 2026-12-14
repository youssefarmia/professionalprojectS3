from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "HealthPulse_updated.html"
DEFAULT_MODEL_PATH = Path(
    r"C:\Users\yarmi\Documents\Uni\professional project\joblib implementation\models\risk_models.joblib"
)
MODEL_PATH = Path(os.environ.get("RISK_MODELS_PATH", DEFAULT_MODEL_PATH))
app = Flask(__name__)

OUTCOME_LABELS = {
    "elevated_bp": "Elevated blood pressure",
    "hypertension": "Told by a doctor you have high blood pressure",
    "prediabetes_a1c": "Prediabetes (HbA1c 5.7% or higher)",
    "high_glucose": "High fasting blood sugar (100 mg/dL or higher)",
    "low_hdl": "Low HDL ('good') cholesterol",
    "high_uric_acid": "High uric acid",
    "obesity": "Obesity (BMI 30 or higher)",
    "mental_strain": "Depressive symptoms (PHQ-9 score of 10 or higher)",
}


FEATURE_SOURCES = {
    "RIDAGEYR": "age", "RIAGENDR": "sex", "BMXBMI": "bmi",
    "BPXSY1": "sys", "BPXSY2": "sys", "BPXSY3": "sys",
    "BPXDI1": "dia", "BPXDI2": "dia", "BPXDI3": "dia",
    "BPXPLS": "pulse", "LBXTC": "chol", "LBXGLU": "glu",
    "SLD012": "sleep", "PAD680": "sed", "DBQ700": "diet_nhanes",
    "SMQ020": "smoker", "active_min_week": "active",
}


def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"joblib file not found at {MODEL_PATH}."
        )
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict):
        raise TypeError("Expected the saved bundle to be a dictionary.")
    return bundle


def get_model_inputs(payload, feats):
    required_form = {
        "age", "sex", "height", "weight", "sys", "dia", "pulse", "chol",
        "glu", "sleep", "sed", "diet", "smoker", "active",
    }
    missing_form = sorted(required_form - payload.keys())
    if missing_form:
        raise ValueError(f"Missing form fields: {', '.join(missing_form)}")
    try:
        v = {k: float(payload[k]) for k in required_form}
    except (TypeError, ValueError):
        raise ValueError("All submitted measurements must be numeric.") from None
    if not all(np.isfinite(x) for x in v.values()):
        raise ValueError("All submitted measurements must be finite numbers.")
    bounds = {
        "height": (100, 250), "weight": (30, 300), "sys": (70, 250),
        "dia": (40, 150), "pulse": (30, 220), "chol": (80, 500),
        "glu": (40, 500), "sleep": (0, 24), "sed": (0, 1440),
        "diet": (1, 5), "active": (0, 5000),
    }
    out_of_range = [key for key, (low, high) in bounds.items() if not low <= v[key] <= high]
    if out_of_range:
        raise ValueError("Out-of-range form value(s): " + ", ".join(out_of_range))
    if not 18 <= v["age"] <= 30:
        raise ValueError("The models were trained on ages 18–30. Enter an age in that range.")
    if v["sex"] not in (1, 2) or v["smoker"] not in (1, 2):
        raise ValueError("Choose a valid sex and smoking response.")
    bmi = v["weight"] / (v["height"] / 100) ** 2
    values = {
        "age": v["age"], "sex": v["sex"], "bmi": bmi, "sys": v["sys"],
        "dia": v["dia"], "pulse": v["pulse"], "chol": v["chol"],
        "glu": v["glu"], "sleep": v["sleep"], "sed": v["sed"],
        # NHANES DBQ700 is 1=excellent ... 5=poor; UI is 1=poor ... 5=excellent.
        "diet_nhanes": 6 - v["diet"], "smoker": v["smoker"],
        "active": v["active"],
    }
    unsupported = [f for f in feats if f not in FEATURE_SOURCES]
    if unsupported:
        raise ValueError(
            "This model expects features the form cannot supply: "
            + ", ".join(unsupported)
            + ". No prediction was generated."
        )
    row = {f: values[FEATURE_SOURCES[f]] for f in feats}
    return pd.DataFrame([row], columns=feats), bmi


@app.get("/")
def home():
    return send_file(HTML_PATH)


@app.get("/api/health")
def health():
    try:
        bundle = load_bundle()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    return jsonify({"ok": True, "outcomes": list(bundle)})


@app.post("/api/predict")
def predict():
    try:
        bundle = load_bundle()
        payload = request.get_json(force=True)
        predictions = []
        issues = []
        for name, item in bundle.items():
            if not isinstance(item, dict) or "model" not in item or "feats" not in item:
                issues.append(f"{name}: saved entry lacks model/feats")
                continue
            try:
                X, bmi = get_model_inputs(payload, list(item["feats"]))
                model = item["model"]
                if hasattr(model, "feature_names_in_"):
                    expected = list(model.feature_names_in_)
                    if expected != list(X.columns):
                        raise ValueError(f"Saved model columns differ: {expected}")
                probability = float(model.predict_proba(X)[0, 1])
                predictions.append({
                    "key": name, "label": OUTCOME_LABELS.get(name, name.replace("_", " ").title()),
                    "probability": probability,
                    "prevalence": item.get("prevalence"),
                    "auc": item.get("auc"),
                })
            except Exception as exc:
                issues.append(f"{name}: {exc}")
        if issues:
            return jsonify({"error": "Some model inputs are incompatible with the form.",
                            "issues": issues, "predictions": predictions}), 422
        if not predictions:
            return jsonify({"error": "The bundle contains no usable saved models."}), 422
        notices = [
            "The training code is described as using the mean of three blood pressure readings; this form has one reading, which is supplied to all three training columns.",
            "The training code derives weekly activity from several moderate and vigorous NHANES questions; this form supplies one activity total.",
        ]
        return jsonify({"bmi": bmi, "predictions": predictions, "notices": notices})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Could not generate predictions: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
