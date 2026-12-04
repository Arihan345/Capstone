"""Clip the big national/global layers to Himachal Pradesh so they can be used and shared.
  python a6/clip_layers.py
Reads  data/raw/ind_ppp_2020.tif (WorldPop), gsw_occurrence_70E_40N.tif (JRC), glim.gdb.zip (GLiM)
Writes data/raw/hp_pop_100m.tif, hp_gsw.tif, hp_glim.geojson"""
import sys; from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import from_bounds
raw = Path("data/raw"); W, S, E, N = 75.4, 30.3, 79.2, 33.4          # Himachal Pradesh plus a margin
def clip(src_name, dst_name):
    dst = raw / dst_name
    if dst.exists(): return print("have", dst)
    with rasterio.open(raw / src_name) as s:
        win = from_bounds(W, S, E, N, s.transform).round_offsets().round_lengths(); a = s.read(1, window=win); tr = s.window_transform(win)
        prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype, crs=s.crs, transform=tr, compress="deflate", nodata=s.nodata)
    with rasterio.open(dst, "w", **prof) as d: d.write(a, 1)
    print("saved", dst, a.shape, a.dtype, "nodata", prof["nodata"], "min/max", float(np.nanmin(np.where(a == (prof["nodata"] if prof["nodata"] is not None else -9e9), np.nan, a))), float(np.nanmax(a)))
clip("ind_ppp_2020.tif", "hp_pop_100m.tif"); clip("gsw_occurrence_70E_40N.tif", "hp_gsw.tif")
dst = raw / "hp_glim.geojson"
if not dst.exists():
    import pyogrio
    from pyproj import Transformer                                  # GLiM is stored in World Eckert IV (metres), not degrees
    tf = Transformer.from_crs("EPSG:4326", "ESRI:54012", always_xy=True)
    xs, ys = zip(*[tf.transform(x, y) for x in np.linspace(W, E, 20) for y in np.linspace(S, N, 20)])
    g = pyogrio.read_dataframe("/vsizip/" + str(raw / "glim.gdb.zip"), layer="GLiM_export", bbox=(min(xs), min(ys), max(xs), max(ys)))
    g = g.set_crs("ESRI:54012", allow_override=True).to_crs("EPSG:4326")
    print("GLiM polygons in box:", len(g), "columns:", list(g.columns)); print(g.drop(columns="geometry").head(3).to_string())
    g["geometry"] = g.geometry.simplify(0.001); g.to_file(dst, driver="GeoJSON"); print("saved", dst)
else: print("have", dst)
