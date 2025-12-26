import os
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt

# ----------------------------
# CONFIG
# ----------------------------
BASE_DIR = r"C:\Users\kanch\Desktop\landslide_detection"
PHASE_E_DIR = os.path.join(BASE_DIR, "phase_e")

MODEL_PATH = os.path.join(PHASE_E_DIR, "xgb_static_model.json")
TRAIN_CSV = os.path.join(BASE_DIR, "phase_d", "samples_train.csv")
GAIN_CSV = os.path.join(PHASE_E_DIR, "feature_importance_gain.csv")

OUT_SHAP_VALUES = os.path.join(PHASE_E_DIR, "shap_values.npy")
OUT_BAR = os.path.join(PHASE_E_DIR, "shap_summary_bar.png")
OUT_BEESWARM = os.path.join(PHASE_E_DIR, "shap_summary_beeswarm.png")
OUT_COMBINED = os.path.join(PHASE_E_DIR, "feature_importance_combined.csv")
OUT_LOCAL_PDF = os.path.join(PHASE_E_DIR, "shap_local_examples.pdf")

FEATURES = [
    "elevation",
    "slope",
    "aspect",
    "profile_curvature",
    "plan_curvature",
    "ndvi",
    "rainfall"
]

# For memory safety (document this in paper)
MAX_SHAP_SAMPLES = 200_000
N_LOCAL_EXAMPLES = 10

# ----------------------------
# STEP 1 — LOAD DATA
# ----------------------------
print("Loading training data...")
df = pd.read_csv(TRAIN_CSV)

X = df[FEATURES]
y = df["label"]

# Optional controlled subsampling for SHAP
if len(X) > MAX_SHAP_SAMPLES:
    X = X.sample(MAX_SHAP_SAMPLES, random_state=42)
    print(f"SHAP computed on subset: {MAX_SHAP_SAMPLES} samples")

# ----------------------------
# STEP 2 — LOAD MODEL
# ----------------------------
print("Loading trained model...")
model = xgb.Booster()
model.load_model(MODEL_PATH)

# ----------------------------
# STEP 3 — CREATE EXPLAINER
# ----------------------------
print("Creating SHAP TreeExplainer...")
explainer = shap.TreeExplainer(model)

# ----------------------------
# STEP 4 — COMPUTE SHAP VALUES
# ----------------------------
print("Computing SHAP values...")
shap_values = explainer.shap_values(X)

np.save(OUT_SHAP_VALUES, shap_values)
print(f"Saved SHAP values → {OUT_SHAP_VALUES}")

# ----------------------------
# STEP 5 — GLOBAL EXPLANATIONS
# ----------------------------
print("Generating SHAP summary plots...")

plt.figure()
shap.summary_plot(
    shap_values,
    X,
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(OUT_BAR, dpi=300)
plt.close()

plt.figure()
shap.summary_plot(
    shap_values,
    X,
    show=False
)
plt.tight_layout()
plt.savefig(OUT_BEESWARM, dpi=300)
plt.close()

print("Saved global SHAP plots")

# ----------------------------
# STEP 6 — COMBINED IMPORTANCE TABLE
# ----------------------------
print("Creating combined importance table...")

gain_df = pd.read_csv(GAIN_CSV)

mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap": mean_abs_shap
})

combined = gain_df.merge(shap_df, on="feature", how="inner")
combined.to_csv(OUT_COMBINED, index=False)

print(f"Saved combined importance → {OUT_COMBINED}")

# ----------------------------
# STEP 7 — LOCAL EXPLANATIONS
# ----------------------------
print("Generating local SHAP explanations...")

# Pick examples
high_risk = df[df["label"] == 1].sample(
    min(N_LOCAL_EXAMPLES, df[df["label"] == 1].shape[0]),
    random_state=42
)[FEATURES]

low_risk = df[df["label"] == 0].sample(
    N_LOCAL_EXAMPLES,
    random_state=42
)[FEATURES]

examples = pd.concat([high_risk, low_risk])

print("Generating local SHAP waterfall plots...")

shap_vals_local = explainer.shap_values(examples)

with plt.rc_context({"figure.figsize": (8, 5)}):
    for i in range(min(len(examples), N_LOCAL_EXAMPLES)):
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_vals_local[i],
                base_values=explainer.expected_value,
                data=examples.iloc[i],
                feature_names=FEATURES
            ),
            show=False
        )
        plt.tight_layout()
        plt.savefig(
            OUT_LOCAL_PDF.replace(".pdf", f"_example_{i+1}.png"),
            dpi=300
        )
        plt.close()


print(f"Saved local explanations → {OUT_LOCAL_PDF}")

# ----------------------------
# DONE
# ----------------------------
print("\nE5 COMPLETE")
print("Model-1 explainability finished and frozen.")
