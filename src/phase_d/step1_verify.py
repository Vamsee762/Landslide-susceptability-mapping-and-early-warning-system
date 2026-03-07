import rasterio
from math import isclose

paths = {
    "elevation": "../data_features/terrain/elevation_utm43.tif",
    "slope": "../data_features/terrain/slope_deg_utm43.tif",
    "aspect": "../data_features/terrain/aspect_utm43.tif",
    "profile_curvature": "../data_features/terrain/profile_curvature_utm43.tif",
    "plan_curvature": "../data_features/terrain/plan_curvature_utm43.tif",
    "ndvi": "../data_features/vegetation/ndvi_utm43_res30.tif",
    "rainfall": "../data_features/climate/rainfall_mean_utm43_res30.tif",
    "label": "../data_processed/labels/landslide_label_utm43.tif",
}

meta_ref = None

for name, path in paths.items():
    with rasterio.open(path) as src:
        print(f"\n{name.upper()}")
        print("Shape:", src.shape)
        print("CRS:", src.crs)
        print("Transform:", src.transform)

        if meta_ref is None:
            ref_shape = src.shape
            ref_crs = src.crs
            ref_transform = src.transform
        else:
            assert src.shape == ref_shape, f"Shape mismatch in {name}"
            assert src.crs == ref_crs, f"CRS mismatch in {name}"

        for a, b in zip(src.transform, ref_transform):
            assert isclose(a, b, rel_tol=1e-9), f"Transform mismatch in {name}"


print("\nSTEP D1 PASSED: All rasters are perfectly aligned.")
