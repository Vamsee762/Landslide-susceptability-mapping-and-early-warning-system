import rasterio
import numpy as np
import pandas as pd
from math import isclose

# ---- INPUT RASTER PATHS (LOCKED ORDER) ----
rasters = {
    "elevation": "../data_features/terrain/elevation_utm43.tif",
    "slope": "../data_features/terrain/slope_deg_utm43.tif",
    "aspect": "../data_features/terrain/aspect_utm43.tif",
    "profile_curvature": "../data_features/terrain/profile_curvature_utm43.tif",
    "plan_curvature": "../data_features/terrain/plan_curvature_utm43.tif",
    "ndvi": "../data_features/vegetation/ndvi_utm43_res30.tif",
    "rainfall": "../data_features/climate/rainfall_mean_utm43_res30.tif",
    "label": "../data_processed/labels/landslide_label_utm43.tif",
}

arrays = {}
meta_ref = None

# ---- READ + VERIFY ----
for name, path in rasters.items():
    with rasterio.open(path) as src:
        data = src.read(1)
        arrays[name] = data

        meta = (src.shape, src.crs, src.transform)
        if meta_ref is None:
            ref_shape = src.shape
            ref_crs = src.crs
            ref_transform = src.transform
        else:
            assert src.shape == ref_shape, f"Shape mismatch in {name}"
            assert src.crs == ref_crs, f"CRS mismatch in {name}"

            for a, b in zip(src.transform, ref_transform):
                 assert isclose(a, b, rel_tol=1e-9), f"Transform mismatch in {name}"

# ---- BUILD VALID PIXEL MASK ----
mask = np.ones_like(arrays["label"], dtype=bool)

for name, arr in arrays.items():
    mask &= np.isfinite(arr)

mask &= np.isin(arrays["label"], [0, 1])

# ---- EXTRACT VALUES ----
rows, cols = np.where(mask)

data_dict = {
    "row": rows,
    "col": cols,
    "elevation": arrays["elevation"][mask],
    "slope": arrays["slope"][mask],
    "aspect": arrays["aspect"][mask],
    "profile_curvature": arrays["profile_curvature"][mask],
    "plan_curvature": arrays["plan_curvature"][mask],
    "ndvi": arrays["ndvi"][mask],
    "rainfall": arrays["rainfall"][mask],
    "label": arrays["label"][mask].astype(int),
}

df = pd.DataFrame(data_dict)

# ---- WRITE CSV ----
from pathlib import Path

# landslide_detection/
# ├── phase_d/
# │   └── step_d3.py
# ├── data_processed/
BASE_DIR = Path(__file__).resolve().parent        # phase_d
OUTPUT_DIR = BASE_DIR.parent / "data_processed"   # landslide_detection/data_processed
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_csv = OUTPUT_DIR / "samples_full.csv"
df.to_csv(output_csv, index=False)

# ---- REPORT ----
print("STEP D3 COMPLETE")
print("Saved to:", output_csv)
print("Shape:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())