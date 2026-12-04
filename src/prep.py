"""Build (and cache) the raster layers every routing experiment needs, so they are computed once."""
import numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from . import config as C, grid, features, inventory, model

DEM_FILE = "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif"

def load_layers(cache="models/layers.npz", force=False):
    p = Path(cache)
    dem, transform = grid.onto_grid(C.RAW / DEM_FILE)
    if p.exists() and not force:
        z = np.load(p)
        return {**{k: z[k] for k in z.files}, "transform": transform}
    Path("models").mkdir(exist_ok=True)
    dem, transform, stack, names = features.build_stack_buffered(C.RAW / DEM_FILE)
    pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
    pos = pos.cx[transform.c: transform.c + transform.a * dem.shape[1], transform.f + transform.e * dem.shape[0]: transform.f].reset_index(drop=True)
    neg = inventory.sample_negatives(pos, dem.shape, transform, n=len(pos))
    X = np.vstack([inventory.sample_stack(stack, transform, pos), inventory.sample_stack(stack, transform, neg)])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    ok = np.isfinite(X).all(1)
    m = model.fit(X[ok], y[ok], kind="rf")
    lsm = model.predict_raster(m, stack)
    g = lambda n: stack[names.index(n)]
    dem_f = np.nan_to_num(dem, nan=float(np.nanmedian(dem)))
    layers = dict(dem_f=dem_f.astype("float32"), slope=g("slope"), lsm=lsm, tpi=g("tpi"), relief=g("relief"),
                  dist_stream=g("dist_stream"), stream=(g("flow_acc_log") > np.log1p(500)),
                  slide_xy=np.array([[q.x, q.y] for q in pos.geometry]))
    Path(cache).parent.mkdir(exist_ok=True)
    np.savez_compressed(p, **layers)
    return {**layers, "transform": transform}
