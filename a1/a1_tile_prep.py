"""A0/A1: build the whole-tile layer cache (30 m, about 94 x 111 km): terrain features, hazard score, streams, land cover.
Usage: python a1_tile_prep.py            (about 5 to 8 minutes in the cloud; land cover is added if data/raw/worldcover_tile.tif exists)"""
import sys, time, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from rasterio.transform import rowcol, Affine
from src import config as C, grid, features, inventory, prep
TILE = (75.9999, 32.0001, 76.9999, 33.0)
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)
def landcover(tf, shape, path="data/raw/worldcover_tile.tif"):
    import rasterio
    from rasterio.warp import reproject, Resampling
    out = np.zeros(shape, "uint8")
    if not Path(path).exists(): log("no land cover file; zeros"); return out
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.nearest)
    return out
if __name__ == "__main__":
    grid.BBOX_WGS84 = TILE
    dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; log("grid", dem.shape)
    g = lambda n: stack[names.index(n)]; log("features")
    pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
    pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
    P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H-1), np.clip(pc, 0, W-1)] = True
    domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem)
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=0, valid=domain)
    X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; ok = np.isfinite(X).all(1)
    rf = RandomForestClassifier(200, n_jobs=-1, class_weight="balanced", random_state=0).fit(X[ok], y[ok]); log("hazard model trained on", int(ok.sum()))
    lsm = np.zeros((H, W), "float32")
    for r0 in range(0, H, 150):
        blk = np.nan_to_num(stack[:, r0:r0+150, :].reshape(len(names), -1).T); lsm[r0:r0+150] = rf.predict_proba(blk)[:, 1].reshape(-1, W)
    log("hazard raster")
    lc = landcover(tf, dem.shape)
    np.savez_compressed("models/tile_layers.npz", dem_f=np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"), slope=g("slope"), lsm=lsm, tpi=g("tpi"),
                        relief=g("relief"), dist_stream=g("dist_stream"), stream=(g("flow_acc_log") > np.log1p(500)), lc=lc, x0=tf.c, y0=tf.f)
    log("saved models/tile_layers.npz")
    # per-fold hazard layers: for quadrant q, train only on landslides and negatives OUTSIDE quadrant q (no leakage into the held-out road test)
    from pyproj import Transformer
    inv = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True)
    xs = tf.c + tf.a * (np.arange(W) + .5); ys = tf.f + tf.e * (np.arange(H) + .5)
    lon_c, lat_r = inv.transform(xs, np.full(W, ys[0]))[0], inv.transform(np.full(H, xs[0]), ys)[1]
    quad_grid = (lat_r[:, None] >= 32.5).astype(int) * 2 + (lon_c[None, :] >= 76.5).astype(int)
    pq = quad_grid[np.clip(pr, 0, H-1), np.clip(pc, 0, W-1)]
    folds = {}
    for q in range(4):
        keep = pq != q; posq = pos[keep].reset_index(drop=True)
        negq = inventory.sample_negatives(posq, dem.shape, tf, n=len(posq), seed=0, valid=domain & (quad_grid != q))
        Xq = np.vstack([inventory.sample_stack(stack, tf, posq), inventory.sample_stack(stack, tf, negq)]); yq = np.r_[np.ones(len(posq)), np.zeros(len(negq))]; okq = np.isfinite(Xq).all(1)
        rfq = RandomForestClassifier(200, n_jobs=-1, class_weight="balanced", random_state=0).fit(Xq[okq], yq[okq])
        L = np.zeros((H, W), "float32")
        for r0 in range(0, H, 150):
            blk = np.nan_to_num(stack[:, r0:r0+150, :].reshape(len(names), -1).T); L[r0:r0+150] = rfq.predict_proba(blk)[:, 1].reshape(-1, W)
        folds[f"lsm_q{q}"] = L; log(f"fold {q}: trained on {int(okq.sum())} samples ({int((~keep).sum())} landslides held out)")
    np.savez_compressed("models/tile_lsm_folds.npz", **folds); log("saved models/tile_lsm_folds.npz")
