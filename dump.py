"""
dump.py — Run this ONCE after training (inside the notebook or as a script)
to package all model artefacts needed by app.py.

Expects the following variables to be in scope (all produced by the notebook):
    rf_model        — fitted RandomForestClassifier
    xgb_model       — fitted XGBClassifier
    best_svm        — fitted classical SVC (optional, not used by app.py)
    qsvm            — fitted SVC(kernel='precomputed')
    quantum_kernel  — FidelityQuantumKernel instance
    pca             — fitted PCA (4 components)
    q_min, q_max    — per-component min/max arrays for [0, π] normalisation
    X_tr_q          — normalised quantum training reference (shape QTR × 4)
    scaler          — fitted RobustScaler
    le              — fitted LabelEncoder
"""

import os
import joblib

os.makedirs("models", exist_ok=True)

# ── Classical models ──────────────────────────────────────────────────────────
joblib.dump(rf_model,  "models/random_forest_model.joblib")
print("✅ random_forest_model.joblib")

joblib.dump(xgb_model, "models/xgboost_model.joblib")
print("✅ xgboost_model.joblib")

joblib.dump(best_svm,  "models/classical_svm_model.joblib")
print("✅ classical_svm_model.joblib")

# ── Scaler + encoder (required by app.py) ────────────────────────────────────
joblib.dump(scaler, "models/scaler.joblib")
print("✅ scaler.joblib")

joblib.dump(le, "models/label_encoder.joblib")
print("✅ label_encoder.joblib")

# ── Quantum pipeline (all-in-one dict) ───────────────────────────────────────
# NOTE: quantum_kernel is the FidelityQuantumKernel object, NOT the qsvm model.
#       The two are separate:
#   • quantum_kernel  = FidelityQuantumKernel(feature_map=feature_map)   ← kernel
#   • qsvm            = SVC(kernel='precomputed', ...)                    ← classifier
quantum_pipeline = {
    "pca":            pca,             # sklearn PCA fitted on training PCA coords
    "q_min":          q_min,           # shape (4,)  — per-qubit min for [0,π] scaling
    "q_max":          q_max,           # shape (4,)  — per-qubit max
    "X_tr_q":         X_tr_q,          # shape (QTR, 4) — normalised reference training set
    "qsvm":           qsvm,            # SVC(kernel='precomputed') fitted on K_train_q
    "quantum_kernel": quantum_kernel,  # FidelityQuantumKernel used to evaluate new rows
}
joblib.dump(quantum_pipeline, "models/quantum_pipeline.joblib")
print("✅ quantum_pipeline.joblib (pca + q_min + q_max + X_tr_q + qsvm + quantum_kernel)")

print("\n🎉 All artefacts saved to models/")