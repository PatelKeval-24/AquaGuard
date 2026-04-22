"""
AquaGuard - Smart Water Leakage Monitor
Robust Backend API: app.py
"""

import pickle
import os
import logging
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger("aquaguard")

# ─────────────────────────────────────────────
# APP INITIALISATION
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow requests from the HTML frontend

MODEL_PATH = "aquaguard_model.pkl"
REQUIRED_FEATURES = ["Pressure", "Flow_Rate", "Temperature", "Vibration", "RPM"]

# ─────────────────────────────────────────────
# LOAD MODEL AT STARTUP
# ─────────────────────────────────────────────
try:
    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)

    MODEL     = payload["model"]
    FEATURES  = payload["features"]
    BASELINES = payload["baselines"]
    METRICS   = payload["metrics"]
    log.info("Model loaded successfully from '%s'", MODEL_PATH)
    log.info("Model metrics → %s", METRICS)
except FileNotFoundError:
    log.critical("'%s' not found. Run model_trainer.py first!", MODEL_PATH)
    MODEL = None
except Exception as exc:
    log.critical("Failed to load model: %s", exc)
    MODEL = None


# ─────────────────────────────────────────────
# HELPER: VALIDATE + PARSE PAYLOAD
# ─────────────────────────────────────────────
def parse_and_validate(data: dict):
    """
    Returns (feature_values_list, error_message).
    feature_values_list is a list of floats in REQUIRED_FEATURES order.
    error_message is None on success, or a descriptive string on failure.
    """
    if not isinstance(data, dict):
        return None, "Request body must be a JSON object."

    parsed = {}
    for feat in REQUIRED_FEATURES:
        if feat not in data:
            return None, f"Missing required field: '{feat}'. All 5 sensor values are required."
        raw = data[feat]
        # Accept string representations as well
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None, f"Field '{feat}' must be a valid number, got: {repr(raw)}"
        if not (-1e9 < val < 1e9):           # sanity bounds
            return None, f"Field '{feat}' value {val} is out of realistic range."
        parsed[feat] = val

    return [parsed[f] for f in REQUIRED_FEATURES], None


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "service":   "AquaGuard API",
        "status":    "online" if MODEL else "degraded — model not loaded",
        "model_ok":  MODEL is not None,
        "metrics":   METRICS if MODEL else {},
        "baselines": BASELINES if MODEL else {},
        "timestamp": datetime.utcnow().isoformat() + "Z"
    })


@app.route("/predict", methods=["POST"])
def predict():
    # ── Model availability guard ──────────────
    if MODEL is None:
        return jsonify({
            "success": False,
            "error":   "Model is not loaded. Please contact the administrator."
        }), 503

    # ── Parse JSON body ───────────────────────
    try:
        body = request.get_json(force=True, silent=True)
    except Exception as exc:
        return jsonify({"success": False, "error": f"Could not parse JSON: {exc}"}), 400

    if body is None:
        return jsonify({"success": False, "error": "Request body is empty or not valid JSON."}), 400

    # ── Validate fields ───────────────────────
    feature_values, validation_error = parse_and_validate(body)
    if validation_error:
        return jsonify({"success": False, "error": validation_error}), 422

    # ── Run inference ─────────────────────────
    try:
        import numpy as np
        X = np.array([feature_values])

        prediction   = int(MODEL.predict(X)[0])
        probabilities = MODEL.predict_proba(X)[0]   # [P(no_leak), P(leak)]
        leak_prob    = float(probabilities[1])
        safe_prob    = float(probabilities[0])

        # Risk tier
        if leak_prob >= 0.80:
            risk_tier = "CRITICAL"
        elif leak_prob >= 0.50:
            risk_tier = "HIGH"
        elif leak_prob >= 0.25:
            risk_tier = "MODERATE"
        else:
            risk_tier = "LOW"

        # Human-readable message
        if prediction == 1:
            label   = "Leak Detected"
            message = (
                f"⚠️  ALERT — Sensor anomaly detected! "
                f"There is a {leak_prob*100:.1f}% probability of an active water leak. "
                f"Immediate inspection recommended."
            )
        else:
            label   = "No Leak"
            message = (
                f"✅  All systems nominal. "
                f"Sensors report a {safe_prob*100:.1f}% probability that the pipeline is operating safely."
            )

        log.info(
            "Prediction: %s | Leak prob: %.2f%% | Input: %s",
            label, leak_prob * 100,
            dict(zip(REQUIRED_FEATURES, feature_values))
        )

        return jsonify({
            "success":       True,
            "prediction":    prediction,
            "label":         label,
            "leak_probability":  round(leak_prob * 100, 2),
            "safe_probability":  round(safe_prob * 100, 2),
            "risk_tier":     risk_tier,
            "message":       message,
            "baselines":     BASELINES,
            "input_values":  dict(zip(REQUIRED_FEATURES, feature_values)),
            "timestamp":     datetime.utcnow().isoformat() + "Z"
        })

    except Exception as exc:
        log.exception("Prediction failed: %s", exc)
        return jsonify({
            "success": False,
            "error":   f"Internal inference error: {str(exc)}"
        }), 500


@app.route("/baselines", methods=["GET"])
def baselines():
    """Return the normal sensor baseline values for frontend charting."""
    if MODEL is None:
        return jsonify({"success": False, "error": "Model not loaded."}), 503
    return jsonify({
        "success":   True,
        "baselines": BASELINES,
        "metrics":   METRICS
    })


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting AquaGuard API on http://0.0.0.0:%d", port)
    app.run(host="0.0.0.0", port=port, debug=False)
