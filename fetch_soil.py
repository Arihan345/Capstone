"""A0 Tier 2: SoilGrids 2.0 (ISRIC) clay, sand and coarse-fragment content, mean prediction, clipped to our tile on a 30 m grid.
Reads only the window we need from ISRIC's cloud-optimised VRTs (GDAL /vsicurl/). Untested from my side (the cloud sandbox cannot reach ISRIC), so if one layer fails the others still run.
Output: data/raw/soilgrids_tile.npz (arrays: clay_0_5, clay_15_30, sand_0_5, sand_15_30, cfvo_0_5, cfvo_15_30 on the 3739 x 3183 grid; units are SoilGrids native: g/kg, cm3/dm3)
Usage: python fetch_soil.py      (needs internet; ~5 to 15 minutes)"""
import numpy as np, rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
W, S, E, N = 75.9999, 32.0001, 76.9999, 33.0
CRS = "EPSG:32643"; RES = 30
minx, miny, maxx, maxy = transform_bounds("EPSG:4326", CRS, W, S, E, N); w, h = int((maxx - minx) / RES), int((maxy - miny) / RES)
tf = from_origin(minx, maxy, RES, RES)
BASE = "https://files.isric.org/soilgrids/latest/data/{v}/{v}_{d}_mean.vrt"
out = {}
for v in ("clay", "sand", "cfvo"):
    for d in ("0-5cm", "15-30cm"):
        key = f"{v}_{d.replace('cm','').replace('-','_')}"
        try:
            with rasterio.open("/vsicurl/" + BASE.format(v=v, d=d)) as src:
                with WarpedVRT(src, crs=CRS, transform=tf, width=w, height=h, resampling=Resampling.bilinear) as vrt:
                    a = vrt.read(1).astype("float32")
                    if vrt.nodata is not None: a[a == vrt.nodata] = np.nan
            out[key] = a; print(key, "ok", a.shape, "mean", float(np.nanmean(a)), flush=True)
        except Exception as ex: print(key, "FAILED:", ex, flush=True)
if out: np.savez_compressed("data/raw/soilgrids_tile.npz", **out); print("saved data/raw/soilgrids_tile.npz", list(out))
else: print("nothing downloaded")
