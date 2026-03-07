import rasterio
import numpy as np
import xgboost as xgb

# ---------------- CONFIG ----------------
MODEL_PATH = "xgb_static_model.json"

RASTERS = {
    "elevation": "../data_features/terrain/elevation_utm43.tif",
    "slope": "../data_features/terrain/slope_deg_utm43.tif",
    "aspect": "../data_features/terrain/aspect_utm43.tif",
    "profile_curvature": "../data_features/terrain/profile_curvature_utm43.tif",
    "plan_curvature": "../data_features/terrain/plan_curvature_utm43.tif",
    "ndvi": "../data_features/vegetation/ndvi_utm43_res30.tif",
    "rainfall": "../data_features/climate/rainfall_mean_utm43_res30.tif",
}

OUT_RASTER = "susceptibility_probability_utm43.tif"
# ----------------------------------------

print("Loading trained model...")
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

arrays = []
meta = None

print("Reading feature rasters...")
for name, path in RASTERS.items():
    with rasterio.open(path) as src:
        arr = src.read(1)
        arrays.append(arr)

        if meta is None:
            meta = src.meta.copy()

# ---- Stack features ----
stack = np.stack(arrays, axis=-1)
h, w, n_features = stack.shape

# ---- Mask invalid pixels ----
mask = np.all(np.isfinite(stack), axis=-1)

# ---- Prepare input for model ----
X = stack[mask]

print("Predicting probabilities...")
probs = model.predict_proba(X)[:, 1]

# ---- Create output raster ----
out = np.full((h, w), np.nan, dtype="float32")
out[mask] = probs

meta.update({
    "dtype": "float32",
    "count": 1,
    "nodata": np.nan
})

with rasterio.open(OUT_RASTER, "w", **meta) as dst:
    dst.write(out, 1)

print("E3 COMPLETE")
print("Output written:", OUT_RASTER)
