import rasterio
import xgboost as xgb
import pandas as pd
import numpy as np
from pyproj import Transformer

# -------------------------------
# USER INPUT
# -------------------------------
lat = float(input("Enter latitude  : "))
lon = float(input("Enter longitude : "))

# -------------------------------
# FEATURE ORDER (MUST MATCH TRAINING)
# -------------------------------
FEATURES = [
    "elevation",
    "slope",
    "aspect",
    "profile_curvature",
    "plan_curvature",
    "ndvi",
    "rainfall"
]

# -------------------------------
# PATHS
# -------------------------------
MODEL_PATH = "/home/shreyx/Desktop/projects/landslide_detection/Phase model/Vamsi made model and deployment/xgb_static_model.json"

RASTER_PATHS = {
    "elevation": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/elevation_utm43.tif",
    "slope": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/slope_deg_utm43.tif",
    "aspect": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/aspect_utm43.tif",
    "profile_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/profile_curvature_utm43.tif",
    "plan_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/plan_curvature_utm43.tif",
    "ndvi": "/home/shreyx/Desktop/projects/landslide_detection/data_features/vegetation/ndvi_utm43.tif",
    "rainfall": "/home/shreyx/Desktop/projects/landslide_detection/data_features/climate/rainfall_mean_utm43.tif"
}

# -------------------------------
# COORDINATE TRANSFORMATION
# -------------------------------
# WGS84 → UTM 43N
transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32643",
    always_xy=True
)

x, y = transformer.transform(lon, lat)

# -------------------------------
# RASTER SAMPLING FUNCTION
# -------------------------------
def sample_raster(raster_path, x, y):
    with rasterio.open(raster_path) as src:
        row, col = src.index(x, y)
        value = src.read(1)[row, col]
        return float(value)

# -------------------------------
# FEATURE EXTRACTION
# -------------------------------
features = {}

for feature in FEATURES:
    try:
        raster_path = RASTER_PATHS[feature]
        features[feature] = sample_raster(raster_path, x, y)
    except Exception as e:
        raise RuntimeError(f"Failed to extract {feature}: {e}")

print("\nExtracted Features:")
for k, v in features.items():
    print(f"{k:20s}: {v}")

# -------------------------------
# LOAD XGBOOST MODEL (JSON)
# -------------------------------
booster = xgb.Booster()
booster.load_model(MODEL_PATH)

# -------------------------------
# PREPARE DATA FOR XGBOOST
# -------------------------------
X = pd.DataFrame([features], columns=FEATURES)
dmatrix = xgb.DMatrix(X, feature_names=FEATURES)

# -------------------------------
# PREDICTION
# -------------------------------
probability = booster.predict(dmatrix)[0]
prediction = int(probability >= 0.5)

print("\n==============================")
print(f"Landslide Susceptibility Probability: {probability:.3f}")

# -------------------------------
# INTERPRETATION
# -------------------------------
if probability >= 0.75:
    print("Risk Level: HIGH")
elif probability >= 0.45:
    print("Risk Level: MODERATE")
else:
    print("Risk Level: LOW")

print(f"Predicted Class: {prediction}")
print("==============================")
