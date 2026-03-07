import pandas as pd
import numpy as np

# ---------------- CONFIG (LOCKED) ----------------
CSV_PATH = "final_samples_full.csv"

BLOCK_SIZE = 100      # pixels (~3 km at 30 m resolution)
TRAIN_RATIO = 0.8
RANDOM_SEED = 42
# -------------------------------------------------

# ---- LOAD DATA ----
df = pd.read_csv(CSV_PATH)

# ---- HARD CHECKS ----
required_cols = {
    "row", "col",
    "elevation", "slope", "aspect",
    "profile_curvature", "plan_curvature",
    "ndvi", "rainfall", "label"
}

missing = required_cols - set(df.columns)
assert not missing, f"Missing required columns: {missing}"

# ---- CREATE SPATIAL BLOCKS ----
df["block_row"] = df["row"] // BLOCK_SIZE
df["block_col"] = df["col"] // BLOCK_SIZE
df["block_id"] = (
    df["block_row"].astype(str) + "_" +
    df["block_col"].astype(str)
)

# ---- BLOCK-LEVEL SPLIT (NO LEAKAGE) ----
unique_blocks = df["block_id"].unique()

rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(unique_blocks)

n_train = int(len(unique_blocks) * TRAIN_RATIO)
train_blocks = set(unique_blocks[:n_train])

df_train = df[df["block_id"].isin(train_blocks)]
df_val   = df[~df["block_id"].isin(train_blocks)]

# ---- DROP SPATIAL AUXILIARY COLUMNS ----
drop_cols = ["row", "col", "block_row", "block_col", "block_id"]
df_train = df_train.drop(columns=drop_cols)
df_val   = df_val.drop(columns=drop_cols)

# ---- WRITE OUTPUTS ----
df_train.to_csv("samples_train.csv", index=False)
df_val.to_csv("samples_validation.csv", index=False)

# ---- REPORT ----
print("STEP D4 COMPLETE (SPATIAL SPLIT)")
print("Train shape:", df_train.shape)
print("Validation shape:", df_val.shape)
print("\nTrain label distribution:")
print(df_train["label"].value_counts())
print("\nValidation label distribution:")
print(df_val["label"].value_counts())
