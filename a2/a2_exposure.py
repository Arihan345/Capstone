"""A2: exposure weight raster from OSM buildings, hospitals, clinics and schools (data/raw/osm_context.json, from fetch_osm_context.py).
E = 1 + kExp * (building density near the cell, scaled so the 95th percentile of occupied cells is 1) + facility bonus. E = 1 everywhere data are absent.
Buildings were fetched for the study area only, so E differs from 1 only inside it; routes are compared on exposure only there."""
import json, numpy as np
from pathlib import Path
from pyproj import Transformer
from scipy import ndimage as ndi
from src import config as C
def exposure(Ly, path="data/raw/osm_context.json", k_exp=1.0, radius_m=300.0):
    E = np.ones(Ly.raw.shape, "float32")
    if not Path(path).exists(): return E, False
    ctx = json.load(open(path)); tf = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True); dens = np.zeros(Ly.raw.shape, "float32")
    def add(lonlat, w=1.0):
        if not len(lonlat): return
        a = np.asarray(lonlat, float); x, y = tf.transform(a[:, 0], a[:, 1]); c = ((x - Ly.transform.c) / 30).astype(int); r = ((Ly.transform.f - y) / 30).astype(int)
        ok = (r >= 0) & (r < dens.shape[0]) & (c >= 0) & (c < dens.shape[1]); np.add.at(dens, (r[ok], c[ok]), w)
    add(ctx.get("buildings", []))
    fac = np.zeros(Ly.raw.shape, "float32"); old = dens; dens = fac; add([[f["lon"], f["lat"]] for f in ctx.get("facilities", []) if f.get("lon") is not None]); fac = ndi.gaussian_filter(dens, radius_m / 30 * 2) ; dens = old
    d = ndi.gaussian_filter(dens, radius_m / 30); occ = d[d > 0]
    if len(occ) == 0: return E, False
    E += (k_exp * np.clip(d / (np.percentile(occ, 95) + 1e-9), 0, 3)).astype("float32"); E += (k_exp * np.clip(fac / (fac.max() + 1e-9), 0, 1)).astype("float32")
    return E, True
