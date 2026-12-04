"""Synthetic DEM + landslide points so the pipeline can be tested before real data arrives.
Writes data/raw/dem.tif and data/raw/landslides.csv. DELETE both before using real data."""
import numpy as np, rasterio, pandas as pd
from rasterio.transform import from_bounds
from scipy import ndimage as ndi
from src.config import BBOX_WGS84, RAW
RAW.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
H, W = 1200, 1100
z = sum(ndi.gaussian_filter(rng.normal(size=(H, W)), s) * s * a for s, a in [(80, 9), (30, 5), (12, 1.5)])
z = (z - z.min()) / np.ptp(z) * 2200 + 1000
tf = from_bounds(*BBOX_WGS84, W, H)
with rasterio.open(RAW / "dem.tif", "w", driver="GTiff", height=H, width=W, count=1,
                   dtype="float32", crs="EPSG:4326", transform=tf) as d: d.write(z.astype("float32"), 1)
gy, gx = np.gradient(z, 30); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
p = sl ** 3; p /= p.sum()
idx = rng.choice(p.size, 300, replace=False, p=p.ravel())
r, c = np.unravel_index(idx, p.shape)
lon, lat = rasterio.transform.xy(tf, r, c)
pd.DataFrame({"longitude": lon, "latitude": lat}).to_csv(RAW / "landslides.csv", index=False)
print("demo data written; slope max", sl.max().round(1))
