"""A0: download ESA WorldCover 2021 (10 m land cover) for the Copernicus tile, reading only the part we need from the public cloud file.
Output: data/raw/worldcover_tile.tif (classes 10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up, 60 bare, 70 snow, 80 water, 90 wetland ...)
Usage (needs internet):  python fetch_worldcover.py"""
import rasterio
from rasterio.windows import from_bounds
URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N30E075_Map.tif"
W, S, E, N = 75.9999, 32.0001, 76.9999, 33.0
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
    with rasterio.open(URL) as src:
        win = from_bounds(W, S, E, N, src.transform)
        h, w = 3600, 3600                                   # about 30 m pixels
        arr = src.read(1, window=win, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)
        tr = rasterio.transform.from_bounds(W, S, E, N, w, h)
        prof = dict(driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs="EPSG:4326", transform=tr, compress="deflate")
with rasterio.open("data/raw/worldcover_tile.tif", "w", **prof) as dst: dst.write(arr, 1)
import numpy as np
u, c = np.unique(arr, return_counts=True); print(dict(zip(u.tolist(), (100 * c / c.sum()).round(1).tolist())))
print("saved data/raw/worldcover_tile.tif")
