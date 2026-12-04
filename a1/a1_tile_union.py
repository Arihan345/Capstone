"""Hazard sensitivity layers: per-quadrant held-out hazard maps trained on the UNION of catalogues (inventory + GSI probable sites + Bhuvan 2023, one point per polygon), same quadrant split, negatives and RF settings as a1_tile_prep.py.
Writes models/tile_lsm_folds_union.npz (lsm_q0..3). Used only as a routing sensitivity (a8/a8_union_routes.py); the reported hazard model remains inventory-only unless the user decides otherwise."""
import sys, time, numpy as np, pandas as pd, geopandas as gpd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from rasterio.transform import rowcol
from pyproj import Transformer
from src import config as C, grid, features, inventory, prep
TILE = (75.9999, 32.0001, 76.9999, 33.0); t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)
grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; log("grid", dem.shape)
ext = (tf.c, tf.f + tf.e * H, tf.c + tf.a * W, tf.f)
def polys(p): g = gpd.read_file(p).to_crs(C.CRS); return gpd.GeoDataFrame(geometry=g.geometry.representative_point(), crs=C.CRS)
inv = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry").to_crs(C.CRS)
S = [gpd.GeoDataFrame(geometry=inv.geometry, crs=C.CRS), polys("data/raw/gsi_hp/gsi_probable_sites.gpkg"), polys("data/raw/bhuvan/disaster_LS_HIMACHALPRADESH_2023.geojson")]
pos = pd.concat([s.cx[ext[0]:ext[2], ext[1]:ext[3]] for s in S], ignore_index=True); r, c = rowcol(tf, pos.geometry.x.values, pos.geometry.y.values)
pos = pos.assign(_k=np.asarray(r) * 100000 + np.asarray(c)).drop_duplicates("_k").drop(columns="_k").reset_index(drop=True); pos = gpd.GeoDataFrame(pos, geometry="geometry", crs=C.CRS); log("positives", len(pos))
P = np.c_[pos.geometry.x, pos.geometry.y]; pr, pc = rowcol(tf, P[:, 0], P[:, 1]); pr, pc = np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)
m = np.zeros(dem.shape, bool); m[pr, pc] = True; domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem); del m
inv_t = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True); xs = tf.c + tf.a * (np.arange(W) + .5); ys = tf.f + tf.e * (np.arange(H) + .5)
lon_c, lat_r = inv_t.transform(xs, np.full(W, ys[0]))[0], inv_t.transform(np.full(H, xs[0]), ys)[1]; quad_grid = (lat_r[:, None] >= 32.5).astype(int) * 2 + (lon_c[None, :] >= 76.5).astype(int); pq = quad_grid[pr, pc]
folds = {}
for q in range(4):
    keep = pq != q; posq = pos[keep].reset_index(drop=True)
    negq = inventory.sample_negatives(posq, dem.shape, tf, n=len(posq), seed=0, valid=domain & (quad_grid != q))
    Xq = np.vstack([inventory.sample_stack(stack, tf, posq), inventory.sample_stack(stack, tf, negq)]); yq = np.r_[np.ones(len(posq)), np.zeros(len(negq))]; ok = np.isfinite(Xq).all(1)
    rf = RandomForestClassifier(200, n_jobs=-1, class_weight="balanced", random_state=0).fit(Xq[ok], yq[ok]); L = np.zeros((H, W), "float32")
    for r0 in range(0, H, 150):
        blk = np.nan_to_num(stack[:, r0:r0 + 150, :].reshape(len(names), -1).T); L[r0:r0 + 150] = rf.predict_proba(blk)[:, 1].reshape(-1, W)
    folds[f"lsm_q{q}"] = L; log(f"fold {q}: trained on {int(ok.sum())} samples ({int((~keep).sum())} positives held out)")
np.savez_compressed("models/tile_lsm_folds_union.npz", **folds); log("saved models/tile_lsm_folds_union.npz")
