"""
Flask API — Quantum Climate Classifier
Serves RF, XGBoost, and Quantum-SVM predictions in parallel,
plus a comparison module that selects the optimal prediction.
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__)

# ──────────────────────────────────────────────
#  Rebuild quantum kernel locally (version-safe)
# ──────────────────────────────────────────────
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

feature_map    = ZZFeatureMap(feature_dimension=4, reps=3, entanglement='full')
quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

# ──────────────────────────────────────────────
#  Load classical models + scaler + encoder
# ──────────────────────────────────────────────
rf_model  = joblib.load("models/random_forest_model.joblib")
xgb_model = joblib.load("models/xgboost_model.joblib")
scaler    = joblib.load("models/scaler.joblib")
le        = joblib.load("models/label_encoder.joblib")

# ──────────────────────────────────────────────
#  Load quantum pipeline (no kernel inside file)
# ──────────────────────────────────────────────
qpipe      = joblib.load("models/quantum_pipeline.joblib")
pca        = qpipe["pca"]
q_min      = qpipe["q_min"]
q_max      = qpipe["q_max"]
X_tr_q     = qpipe["X_tr_q"]
qsvm_model = qpipe["qsvm"]

print("✅ All models loaded successfully")

# ──────────────────────────────────────────────
#  Known validation accuracies from training
#  Used by the comparison module for weighting
# ──────────────────────────────────────────────
MODEL_ACCURACIES = {
    "RandomForest": 0.965,   # update these with your actual training results
    "XGBoost":      0.972,
    "QuantumSVM":   0.880,
}

# ──────────────────────────────────────────────
#  Feature engineering (mirrors training exactly)
# ──────────────────────────────────────────────
def engineer_features(T2M, PREC, RH, WS, T_RANGE=None, SUNSHINE=None, SOIL_M=None):
    T_RANGE  = T_RANGE  if T_RANGE  is not None else abs(T2M * 0.4 + 5)
    SUNSHINE = SUNSHINE if SUNSHINE is not None else 6.0
    SOIL_M   = SOIL_M   if SOIL_M   is not None else RH / 200

    raw = [T2M, PREC, RH, WS, T_RANGE, SUNSHINE, SOIL_M]
    eng = [
        T2M / (PREC + 0.001),
        T2M * RH / 100,
        PREC / (WS + 0.001),
        (T2M + 17.8) * SUNSHINE / 25.0,
        SOIL_M * RH,
        T_RANGE * (1 - RH / 100),
        T2M - (WS * 0.7),
        np.log1p(PREC),
        T2M ** 2,
    ]
    return np.array(raw + eng).reshape(1, -1)


# ──────────────────────────────────────────────
#  Per-model prediction helpers
# ──────────────────────────────────────────────
def predict_rf(data_scaled):
    pred      = rf_model.predict(data_scaled)
    proba     = rf_model.predict_proba(data_scaled)[0]
    label     = le.inverse_transform(pred)[0]
    classes   = le.inverse_transform(np.arange(len(proba)))
    return {
        "prediction": label,
        "confidence": float(proba.max()),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
    }


def predict_xgb(data_scaled):
    pred      = xgb_model.predict(data_scaled)
    proba     = xgb_model.predict_proba(data_scaled)[0]
    label     = le.inverse_transform(pred)[0]
    classes   = le.inverse_transform(np.arange(len(proba)))
    return {
        "prediction": label,
        "confidence": float(proba.max()),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
    }


def predict_qsvm(data_scaled):
    x_pca = pca.transform(data_scaled)
    x_q   = (x_pca - q_min) / (q_max - q_min + 1e-8) * np.pi
    x_q   = np.clip(x_q, 0, np.pi)
    K     = quantum_kernel.evaluate(x_q, X_tr_q)
    pred  = qsvm_model.predict(K)
    label = le.inverse_transform(pred)[0]

    # QSVM with precomputed kernel: use decision_function for confidence proxy
    try:
        dec    = qsvm_model.decision_function(K)[0]
        # Softmax-normalise decision scores to get pseudo-probabilities
        dec_arr = np.array(dec) if hasattr(dec, '__len__') else np.array([dec])
        exp_d   = np.exp(dec_arr - dec_arr.max())
        proba   = exp_d / exp_d.sum()
        classes = le.inverse_transform(np.arange(len(proba)))
        prob_dict = {c: round(float(p), 4) for c, p in zip(classes, proba)}
        confidence = float(proba.max())
    except Exception:
        prob_dict  = {}
        confidence = 0.75  # fallback estimate

    return {
        "prediction": label,
        "confidence": confidence,
        "probabilities": prob_dict,
    }


# ──────────────────────────────────────────────
#  Comparison module
# ──────────────────────────────────────────────
def compare_and_select(rf_res, xgb_res, qsvm_res):
    """
    Selects the optimal prediction using a weighted voting strategy.

    Strategy:
      1. Each model casts a vote for its predicted class.
      2. Vote weight = model_accuracy × prediction_confidence.
      3. Class with the highest total weight wins.
      4. Agreement level is reported (full / partial / split).
      5. A reasoning string explains the decision.
    """
    models = {
        "RandomForest": rf_res,
        "XGBoost":      xgb_res,
        "QuantumSVM":   qsvm_res,
    }

    # Weighted votes
    vote_weights = {}
    model_details = {}
    for name, res in models.items():
        pred       = res["prediction"]
        confidence = res["confidence"]
        acc        = MODEL_ACCURACIES.get(name, 0.9)
        weight     = acc * confidence
        vote_weights[pred] = vote_weights.get(pred, 0.0) + weight
        model_details[name] = {
            "prediction": pred,
            "confidence": round(confidence, 4),
            "weight":     round(weight, 4),
            "accuracy":   acc,
        }

    # Winning class
    optimal_class  = max(vote_weights, key=vote_weights.get)
    total_weight   = sum(vote_weights.values())
    win_pct        = vote_weights[optimal_class] / total_weight if total_weight > 0 else 0

    # Agreement analysis
    predictions    = [r["prediction"] for r in models.values()]
    unique_preds   = set(predictions)
    agreeing       = [m for m, r in models.items() if r["prediction"] == optimal_class]

    if len(unique_preds) == 1:
        agreement      = "unanimous"
        agreement_msg  = "All 3 models agree — high confidence result."
    elif len(agreeing) == 2:
        dissenter      = [m for m in models if m not in agreeing][0]
        agreement      = "majority"
        agreement_msg  = (
            f"2 of 3 models agree. {dissenter} predicted "
            f"'{models[dissenter]['prediction']}' — overruled by weighted majority."
        )
    else:
        # All 3 predict differently — pick highest weighted
        agreement      = "split"
        agreement_msg  = (
            "All models disagree. Selected by highest accuracy × confidence score. "
            "Consider reviewing input values."
        )

    # Best single model (highest weight for winning class)
    best_model = max(
        {m: d for m, d in model_details.items() if d["prediction"] == optimal_class},
        key=lambda m: model_details[m]["weight"],
        default=max(model_details, key=lambda m: model_details[m]["weight"])
    )

    reasoning = (
        f"Optimal prediction '{optimal_class}' selected via weighted voting "
        f"(weight share: {win_pct:.1%}). {agreement_msg} "
        f"Most confident supporting model: {best_model} "
        f"(accuracy={MODEL_ACCURACIES[best_model]:.1%}, "
        f"confidence={model_details[best_model]['confidence']:.1%})."
    )

    return {
        "optimal_prediction": optimal_class,
        "agreement":          agreement,
        "win_weight_share":   round(win_pct, 4),
        "best_model":         best_model,
        "reasoning":          reasoning,
        "vote_weights":       {k: round(v, 4) for k, v in vote_weights.items()},
        "model_details":      model_details,
    }


# ──────────────────────────────────────────────
#  API endpoints
# ──────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)

    # Parse input
    if "features" in body:
        f        = body["features"]
        T2M      = float(f[0])
        PREC     = float(f[1])
        RH       = float(f[2])
        WS       = float(f[3])
        T_RANGE  = float(f[4]) if len(f) > 4 else None
        SUNSHINE = float(f[5]) if len(f) > 5 else None
        SOIL_M   = float(f[6]) if len(f) > 6 else None
    else:
        try:
            T2M  = float(body["T2M"])
            PREC = float(body["PREC"])
            RH   = float(body["RH"])
            WS   = float(body["WS"])
        except KeyError as e:
            return jsonify({"error": f"Missing required field: {e}"}), 400
        T_RANGE  = body.get("T_RANGE")
        SUNSHINE = body.get("SUNSHINE")
        SOIL_M   = body.get("SOIL_M")

    # Feature engineering + scaling
    raw_features = engineer_features(T2M, PREC, RH, WS, T_RANGE, SUNSHINE, SOIL_M)
    data_scaled  = scaler.transform(raw_features)

    # Parallel predictions
    with ThreadPoolExecutor(max_workers=3) as executor:
        rf_future   = executor.submit(predict_rf,   data_scaled)
        xgb_future  = executor.submit(predict_xgb,  data_scaled)
        qsvm_future = executor.submit(predict_qsvm, data_scaled)

        rf_res   = rf_future.result()
        xgb_res  = xgb_future.result()
        qsvm_res = qsvm_future.result()

    # Comparison + optimal selection
    comparison = compare_and_select(rf_res, xgb_res, qsvm_res)

    return jsonify({
        "RandomForest": rf_res,
        "XGBoost":      xgb_res,
        "QuantumSVM":   qsvm_res,
        "comparison":   comparison,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": list(MODEL_ACCURACIES.keys())})


if __name__ == "__main__":
    app.run(debug=True, threaded=True)