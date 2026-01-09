import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# Load static terrain samples
df = pd.read_csv("/home/shreyx/Desktop/projects/landslide_detection/phase_d/final_samples_full.csv")

# Columns assumed from your file structure
FEATURES = [
    "elevation",
    "slope",
    "aspect",
    "plan_curvature",
    "profile_curvature"
]

X = df[FEATURES]
y = df["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
    eval_metric="auc"
)

model.fit(X_train, y_train)

preds = model.predict_proba(X_val)[:, 1]
print("Static model ROC-AUC:", roc_auc_score(y_val, preds))

joblib.dump(model, "/home/shreyx/Desktop/projects/landslide_detection/Phase model/static_model.pkl")
