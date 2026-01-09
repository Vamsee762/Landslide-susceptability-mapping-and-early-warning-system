import rasterio
import joblib
import pandas as pd
from pyproj import Transformer

# -------------------------------
# USER INPUT
# -------------------------------
lat = float(input("Enter latitude  : "))
lon = float(input("Enter longitude : "))

# -------------------------------
# PATHS (adjust only if needed)
# -------------------------------
MODEL_PATH = "/home/shreyx/Desktop/projects/landslide_detection/Phase model/static_model.pkl"

RASTER_PATHS = {
    "elevation": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/elevation_utm43.tif",
    "slope": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/slope_deg_utm43.tif",
    "aspect": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/aspect_utm43.tif",
    "plan_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/plan_curvature_utm43.tif",
    "profile_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/profile_curvature_utm43.tif",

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

for feature_name, raster_path in RASTER_PATHS.items():
    try:
        features[feature_name] = sample_raster(raster_path, x, y)
    except Exception as e:
        raise RuntimeError(f"Failed to extract {feature_name}: {e}")

print("\nExtracted Features:")
for k, v in features.items():
    print(f"{k:20s}: {v}")

# -------------------------------
# MODEL PREDICTION
# -------------------------------
model = joblib.load(MODEL_PATH)

X = pd.DataFrame([features])
print("\nFeatures passed to model:")
print(X)
print("\n")
susceptibility = model.predict_proba(X)[0][1]

print("\n==============================")
print(f"Landslide Susceptibility Probability: {susceptibility:.3f}")

# -------------------------------
# BASIC INTERPRETATION
# -------------------------------
if susceptibility >= 0.75:
    print("Risk Level: HIGH")
elif susceptibility >= 0.45:
    print("Risk Level: MODERATE")
else:
    print("Risk Level: LOW")

print("==============================")
