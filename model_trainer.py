"""
AquaGuard - Smart Water Leakage Monitor
ML Pipeline: model_trainer.py
Trains a RandomForestClassifier on the GIS leakage dataset and exports the model.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
import argparse
from pathlib import Path
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  AquaGuard - ML Pipeline")
print("=" * 60)

DEFAULT_DATA_PATH = "location_aware_gis_leakage_dataset.csv"
FEATURES   = ["Pressure", "Flow_Rate", "Temperature", "Vibration", "RPM"]
TARGET     = "Leakage_Flag"
MODEL_PATH = "aquaguard_model.pkl"


def resolve_dataset_path(cli_data_path: str | None) -> Path:
    """Resolve dataset path from CLI input or common local defaults."""
    cwd = Path.cwd()

    if cli_data_path:
        candidate = Path(cli_data_path).expanduser()
        if not candidate.is_absolute():
            candidate = cwd / candidate
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"Dataset file not found at: {candidate}. "
            f"Pass a valid path with --data"
        )

    default_candidate = cwd / DEFAULT_DATA_PATH
    if default_candidate.exists():
        return default_candidate

    leakage_candidates = sorted(cwd.glob("*leakage*.csv"))
    if leakage_candidates:
        return leakage_candidates[0]

    any_csv = sorted(cwd.glob("*.csv"))
    if any_csv:
        return any_csv[0]

    raise FileNotFoundError(
        "Dataset CSV not found. Place 'location_aware_gis_leakage_dataset.csv' "
        f"in {cwd} or run: python model_trainer.py --data <path_to_csv>"
    )


parser = argparse.ArgumentParser(description="Train AquaGuard leak detection model")
parser.add_argument(
    "--data",
    type=str,
    default=None,
    help="Path to dataset CSV file (optional)"
)
args = parser.parse_args()

DATA_PATH = resolve_dataset_path(args.data)

print(f"\n[1/5] Loading dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"      Rows: {len(df):,}  |  Columns: {len(df.columns)}")

# Validate required columns
missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

X = df[FEATURES].copy()
y = df[TARGET].copy()

# Drop rows with NaN in features/target
before = len(X)
mask   = X.notna().all(axis=1) & y.notna()
X, y   = X[mask], y[mask]
print(f"      Dropped {before - len(X)} rows with NaN values.")
print(f"      Class balance  →  No Leak: {(y==0).sum():,}  |  Leak: {(y==1).sum():,}")

# ─────────────────────────────────────────────
# 2. TRAIN / TEST SPLIT  (stratified)
# ─────────────────────────────────────────────
print("\n[2/5] Splitting data (80 / 20 stratified) …")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ─────────────────────────────────────────────
# 3. BUILD PIPELINE WITH HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
print("\n[3/5] Training RandomForestClassifier with hyperparameter tuning …")

# Compute class weights to handle imbalance (93 % / 7 % split)
classes     = np.unique(y_train)
weights     = compute_class_weight("balanced", classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, weights))

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    RandomForestClassifier(
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth":    [8, 12, None],
    "clf__min_samples_split": [2, 5],
    "clf__max_features": ["sqrt", "log2"]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="f1",          # optimise for F1 given class imbalance
    n_jobs=-1,
    verbose=1,
    refit=True
)

grid_search.fit(X_train, y_train)

best_model  = grid_search.best_estimator_
best_params = grid_search.best_params_

print(f"\n      Best params: {best_params}")
print(f"      Best CV F1  : {grid_search.best_score_:.4f}")

# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────
print("\n[4/5] Evaluating on held-out test set …")

y_pred      = best_model.predict(X_test)
y_prob      = best_model.predict_proba(X_test)[:, 1]

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)
auc  = roc_auc_score(y_test, y_prob)
cm   = confusion_matrix(y_test, y_pred)

print("\n" + "─" * 50)
print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print("─" * 50)
print("\n  Confusion Matrix:")
print(f"              Predicted 0   Predicted 1")
print(f"  Actual 0  :    {cm[0,0]:>6}        {cm[0,1]:>6}")
print(f"  Actual 1  :    {cm[1,0]:>6}        {cm[1,1]:>6}")
print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Leak", "Leak"]))

# Feature importances (from RF inside the pipeline)
importances = best_model.named_steps["clf"].feature_importances_
print("  Feature Importances:")
for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
    bar = "█" * int(imp * 40)
    print(f"    {feat:<15} {imp:.4f}  {bar}")

# ─────────────────────────────────────────────
# 5. EXPORT MODEL
# ─────────────────────────────────────────────
print(f"\n[5/5] Saving model to '{MODEL_PATH}' …")

# Bundle the model together with metadata the API needs
export_payload = {
    "model":    best_model,
    "features": FEATURES,
    "baselines": {
        feat: float(X[feat].mean())
        for feat in FEATURES
    },
    "metrics": {
        "accuracy":  round(acc, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "roc_auc":   round(auc, 4),
    }
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(export_payload, f)

print(f"      ✓ Model saved successfully.")
print("\n" + "=" * 60)
print("  Pipeline complete — AquaGuard model is ready.")
print("=" * 60 + "\n")
