import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# ---------------- CONFIG ----------------
VAL_CSV = "../phase_d/samples_validation.csv"
MODEL_PATH = "xgb_static_model.json"

FEATURES = [
    "elevation",
    "slope",
    "aspect",
    "profile_curvature",
    "plan_curvature",
    "ndvi",
    "rainfall"
]

LABEL = "label"
THRESHOLD = 0.5
# ----------------------------------------

print("Loading validation data...")
df_val = pd.read_csv(VAL_CSV)

X_val = df_val[FEATURES]
y_val = df_val[LABEL]

print("Loading trained model...")
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

# ---- Predict ----
val_probs = model.predict_proba(X_val)[:, 1]
val_preds = (val_probs >= THRESHOLD).astype(int)

# ---- Metrics ----
auc = roc_auc_score(y_val, val_probs)
precision = precision_score(y_val, val_preds, zero_division=0)
recall = recall_score(y_val, val_preds, zero_division=0)
cm = confusion_matrix(y_val, val_preds)

print("\nE2 — SPATIAL VALIDATION RESULTS")
print(f"ROC-AUC:   {auc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

print("\nConfusion Matrix [TN FP; FN TP]:")
print(cm)
