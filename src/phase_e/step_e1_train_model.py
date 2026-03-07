import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import joblib

# ---------------- CONFIG ----------------
TRAIN_CSV = "../phase_d/samples_train.csv"
VAL_CSV   = "../phase_d/samples_validation.csv"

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
MODEL_OUT = "xgb_static_model.json"
IMP_OUT   = "feature_importance_gain.csv"
# ----------------------------------------

print("Loading data...")

df_train = pd.read_csv(TRAIN_CSV)
df_val   = pd.read_csv(VAL_CSV)

X_train = df_train[FEATURES]
y_train = df_train[LABEL]

X_val = df_val[FEATURES]
y_val = df_val[LABEL]

# ---- Handle imbalance ----
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos

print(f"Scale_pos_weight = {scale_pos_weight:.2f}")

# ---- Model ----
model = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",        # CPU efficient
    max_depth=6,
    learning_rate=0.05,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=8
)

print("Training model...")
model.fit(X_train, y_train)

# ---- Validation (AUC only) ----
val_probs = model.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_val, val_probs)

print(f"Validation ROC-AUC: {auc:.4f}")

# ---- Save model ----
model.save_model(MODEL_OUT)

# ---- Feature importance (GAIN) ----
importance = model.get_booster().get_score(importance_type="gain")
imp_df = pd.DataFrame(
    importance.items(),
    columns=["feature", "gain"]
).sort_values(by="gain", ascending=False)

imp_df.to_csv(IMP_OUT, index=False)

print("E1 COMPLETE")
print("Model saved:", MODEL_OUT)
print("Feature importance saved:", IMP_OUT)
