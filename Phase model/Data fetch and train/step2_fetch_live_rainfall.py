from meteostat import Point, Daily
from datetime import datetime, timedelta
import pandas as pd

# Example: Kodagu district center
LAT = 12.42
LON = 75.73

location = Point(LAT, LON)

end = datetime.today()
start = end - timedelta(days=30)

data = Daily(location, start, end)
data = data.fetch()

# Keep rainfall only
rain = data[["prcp"]].reset_index()
rain.columns = ["date", "rain_mm"]

# Rolling rainfall features
rain["rain_1d"] = rain["rain_mm"]
rain["rain_3d"] = rain["rain_mm"].rolling(3).sum()
rain["rain_7d"] = rain["rain_mm"].rolling(7).sum()
rain["rain_14d"] = rain["rain_mm"].rolling(14).sum()

rain.dropna(inplace=True)

rain.to_csv("/home/shreyx/Desktop/projects/landslide_detection/Phase model/data_dynamic/rainfall_live.csv", index=False)
print("Live rainfall data saved.")
