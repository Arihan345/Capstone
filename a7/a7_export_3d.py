"""Packs terrain for the console's 3D tab: site/dem3d.json = Copernicus DSM (30 m) and the held-out hazard map resampled onto a regular lon/lat grid over the study area.
Usage: PYTHONPATH=. python a7/a7_export_3d.py
Elevation is a surface model (canopy and buildings included), stored as int16 metres; hazard is uint8 (lsm x 255). Lengths: 1 degree of longitude = 111320 m x cos(lat), latitude = 110574 m, applied in the browser."""
import sys, json, base64, numpy as np
sys.path[:0] = ["a1", "."]
import a1_rsf as S
from pyproj import Transformer
from scipy import ndimage as ndi
from src import config as C
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); lsm = folds["lsm_q0"]
LON0, LON1, LAT0, LAT1 = 76.14, 76.46, 32.04, 32.36; DLON, DLAT = 0.000319, 0.00027
lons = np.arange(LON0, LON1, DLON); lats = np.arange(LAT1, LAT0, -DLAT); LO, LA = np.meshgrid(lons, lats)
x, y = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True).transform(LO, LA); t = Ly.transform
col = (x - t.c) / 30.0 - 0.5; row = (t.f - y) / 30.0 - 0.5
z = ndi.map_coordinates(Ly.raw.astype("float32"), [row, col], order=1, mode="nearest"); h = ndi.map_coordinates(lsm.astype("float32"), [row, col], order=1, mode="nearest")
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
out = dict(lon0=LON0, lat0=LAT1, dlon=DLON, dlat=DLAT, w=int(len(lons)), h=int(len(lats)), dem=b64(np.round(z).astype("<i2")), haz=b64(np.clip(h * 255, 0, 255).astype("uint8")),
           zmin=float(z.min()), zmax=float(z.max()), note="Copernicus DSM 30 m (surface model); hazard = held-out landslide susceptibility, quadrant 0")
json.dump(out, open("site/dem3d.json", "w"), separators=(",", ":")); print(out["w"], out["h"], round(len(json.dumps(out)) / 1e6, 2), "MB", out["zmin"], out["zmax"])
