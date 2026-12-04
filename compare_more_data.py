"""Does training on the whole tile help predict landslides INSIDE the study area?
Same test points for both models (study-area points, 3 km spatial blocks held out):
 A = trained on study-area points only     B = trained on study-area points + all points elsewhere in the tile"""
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory, prep
TILE = (75.9999, 32.0001, 76.9999, 33.0)
grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry"); pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H-1), np.clip(pc, 0, W-1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem)
from pyproj import Transformer
tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True); bx0, by0 = tr.transform(76.15, 32.05); bx1, by1 = tr.transform(76.45, 32.35)
inside = lambda xy: (xy[:, 0] >= bx0) & (xy[:, 0] <= bx1) & (xy[:, 1] >= by0) & (xy[:, 1] <= by1)
res = []
for seed in range(5):
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=seed, valid=domain)
    X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    xy = np.vstack([P, [(q.x, q.y) for q in neg.geometry]]); ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
    ins = inside(xy); Xi, yi, gi = X[ins], y[ins], ((xy[ins, 0] // 3000).astype(int) * 100000 + (xy[ins, 1] // 3000).astype(int)); Xo, yo = X[~ins], y[~ins]
    a, b = [], []
    for tr_, te in GroupKFold(5).split(Xi, yi, gi):
        ma = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xi[tr_], yi[tr_])
        mb = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(np.vstack([Xi[tr_], Xo]), np.r_[yi[tr_], yo])
        a.append(roc_auc_score(yi[te], ma.predict_proba(Xi[te])[:, 1])); b.append(roc_auc_score(yi[te], mb.predict_proba(Xi[te])[:, 1]))
    res.append((seed, np.mean(a), np.mean(b), int(ins.sum()), int((~ins).sum()))); print(res[-1], flush=True)
r = pd.DataFrame(res, columns=["seed", "study_only", "plus_tile", "n_inside", "n_outside"]); print(r.round(3)); print(r[["study_only", "plus_tile"]].agg(["mean", "std"]).round(3))
print("paired diff mean", (r.plus_tile - r.study_only).mean().round(3), "sd", (r.plus_tile - r.study_only).std().round(3))
