def predict_landslide(lat: float, lon: float) -> dict:
    """
    Returns landslide risk information for a given lat/lon
    """

    import rasterio
    import xgboost as xgb
    import pandas as pd
    import numpy as np
    from pyproj import Transformer
    from meteostat import Point, Daily
    from datetime import datetime, timedelta, UTC

    # ======================================================
    # STATIC MODEL CONFIG
    # ======================================================
    MODEL_PATH = "/home/shreyx/Desktop/projects/landslide_detection/Phase model/Vamsi made model and deployment/xgb_static_model.json"

    STATIC_FEATURES = [
        "elevation",
        "slope",
        "aspect",
        "profile_curvature",
        "plan_curvature",
        "ndvi",
        "rainfall"
    ]

    RASTER_PATHS = {
        "elevation": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/elevation_utm43.tif",
        "slope": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/slope_deg_utm43.tif",
        "aspect": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/aspect_utm43.tif",
        "profile_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/profile_curvature_utm43.tif",
        "plan_curvature": "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/plan_curvature_utm43.tif",
        "ndvi": "/home/shreyx/Desktop/projects/landslide_detection/data_features/vegetation/ndvi_utm43.tif",
        "rainfall": "/home/shreyx/Desktop/projects/landslide_detection/data_features/climate/rainfall_mean_utm43.tif"
    }

    # ======================================================
    # COORDINATE TRANSFORMATION
    # ======================================================
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    x, y = transformer.transform(lon, lat)

    def sample_raster(path, x, y):
        with rasterio.open(path) as src:
            r, c = src.index(x, y)
            val = src.read(1)[r, c]
            if src.nodata is not None and val == src.nodata:
                return np.nan
            return float(val)

    # ======================================================
    # STEP 1 — STATIC SUSCEPTIBILITY
    # ======================================================
    static_features = {
        f: sample_raster(RASTER_PATHS[f], x, y)
        for f in STATIC_FEATURES
    }

    X_static = pd.DataFrame(
        [[static_features[f] for f in STATIC_FEATURES]],
        columns=STATIC_FEATURES
    )

    booster = xgb.Booster()
    booster.load_model(MODEL_PATH)

    P_s = float(
        booster.predict(
            xgb.DMatrix(X_static, feature_names=STATIC_FEATURES)
        )[0]
    )

    # ======================================================
    # STEP 2 — DYNAMIC RAINFALL (FAIL-SAFE)
    # ======================================================
    location = Point(lat, lon)

    end = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
    start = end - timedelta(days=14)

    rain_df = Daily(location, start, end).fetch()
    rain_df = rain_df.dropna(subset=["prcp"])

    rain_available = not rain_df.empty

    if rain_available:
        rain_df["rain_1d"] = rain_df["prcp"]
        rain_df["rain_3d"] = rain_df["prcp"].rolling(3).sum()
        rain_df["rain_7d"] = rain_df["prcp"].rolling(7).sum()
        rain_df["rain_14d"] = rain_df["prcp"].rolling(14).sum()

        rain_latest = rain_df.iloc[-1].fillna(0.0)

        rain_1d = float(rain_latest["rain_1d"])
        rain_3d = float(rain_latest["rain_3d"])
        rain_7d = float(rain_latest["rain_7d"])
    else:
        rain_1d = 0.0
        rain_3d = 0.0
        rain_7d = 0.0

    # ======================================================
    # STEP 3 — HYBRID WARNING LOGIC
    # ======================================================
    alert = "SAFE"
    time_window = "No imminent risk"

    if rain_available:
        if P_s >= 0.7:
            if rain_7d >= 250:
                alert = "RED ALERT"
                time_window = "High probability in next 24–72 hours"
            elif rain_3d >= 150:
                alert = "ORANGE WARNING"
                time_window = "Possible occurrence in next 48–72 hours"
            else:
                alert = "ELEVATED RISK"
                time_window = "High susceptibility, but rainfall below trigger thresholds"

        elif 0.4 <= P_s < 0.7:
            if rain_3d >= 120:
                alert = "ORANGE WARNING"
                time_window = "Possible occurrence in next 48–72 hours"
            elif rain_1d >= 80:
                alert = "YELLOW WATCH"
                time_window = "Monitor conditions closely"
            else:
                alert = "MODERATE RISK"
                time_window = "Moderate susceptibility, rainfall below critical levels"

        else:
            if rain_7d >= 300 or rain_3d >= 200:
                alert = "YELLOW WATCH"
                time_window = "Low susceptibility, but extreme rainfall warrants caution"
            else:
                alert = "SAFE"
                time_window = "Low susceptibility and rainfall below critical levels"

    else:
        if P_s >= 0.7:
            alert = "HIGH SUSCEPTIBILITY"
            time_window = "Area has high inherent landslide susceptibility; monitor local conditions"
        elif 0.4 <= P_s < 0.7:
            alert = "MODERATE SUSCEPTIBILITY"
            time_window = "Area has moderate inherent susceptibility; rainfall data unavailable"
        else:
            alert = "LOW SUSCEPTIBILITY"
            time_window = "Area has low inherent susceptibility; rainfall data unavailable"

    # ======================================================
    # RETURN OUTPUT
    # ======================================================
    return {
        "susceptibility": round(P_s, 3),
        "rainfall": {
            "1d": round(rain_1d, 1),
            "3d": round(rain_3d, 1),
            "7d": round(rain_7d, 1),
        },
        "alert": alert,
        "time_window": time_window
    }
