import rasterio
from pyproj import Transformer

# Transformer: UTM 43N → WGS84 (lat/lon)
transformer = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)

def rowcol_to_latlon(raster_path, row, col):
    with rasterio.open(raster_path) as src:
        # Convert row/col to projected coordinates (x, y)
        x, y = src.transform * (col + 0.5, row + 0.5)

        # Convert projected coordinates to lat/lon
        lon, lat = transformer.transform(x, y)

    return lat, lon
row = 498
col = 1270

lat, lon = rowcol_to_latlon(
    "/home/shreyx/Desktop/projects/landslide_detection/data_features/terrain/elevation_utm43.tif",
    row,
    col
)

print(lat, lon)
