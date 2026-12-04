"""A10: larger hazard test with 15 extra DEM-derived factors (multi-scale slope, relief and position, coarse curvature and wetness, height above nearest stream, slope length,
distance to ridge, slope roughness, summer and winter sun exposure), against the same 14-feature baseline, same folds, seeds and rule as the A0 admission test.
Blocks: scale (8), hydro (3), solar (2), other (2) and ALL15. Rule: admitted if mean paired AUC gain > sd of the baseline AUC over seeds AND the gain is positive in every seed.
Output: a10/results/hazard_dem15.csv. Usage: PYTHONPATH=. python a10/a10_hazard_dem15.py"""
import os, numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from pyproj import Transformer
from src import config as C, grid, features, inventory, prep
TILE = (75.9999, 32.0001, 76.9999, 33.0); grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; print("terrain stack", stack.shape, names, flush=True)
tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True); bx0, by0 = tr.transform(76.15, 32.05); bx1, by1 = tr.transform(76.45, 32.35)
ra, ca = rowcol(tf, [bx0, bx1], [by1, by0]); r0, r1 = max(min(ra) - 120, 0), min(max(ra) + 120, H); c0, c1 = max(min(ca) - 120, 0), min(max(ca) + 120, W)   # study box + 120 cells so every filter sees its full window
from affine import Affine
dem = dem[r0:r1, c0:c1]; stack = np.ascontiguousarray(stack[:, r0:r1, c0:c1]); tf = tf * Affine.translation(c0, r0); H, W = dem.shape; print("cropped to", dem.shape, flush=True)
dem = np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"); R = C.RES
sl = features.slope_deg(dem); acc = np.expm1(stack[names.index("flow_acc_log")]).astype("float64")
gy, gx = np.gradient(dem, R); asp = np.arctan2(-gx, gy)
def mean(a, k): return ndi.uniform_filter(a, size=k)
def sunexp(az_deg, el_deg):                                   # cosine of the angle between the surface normal and the sun, floored at 0
    az, el = np.radians(az_deg), np.radians(el_deg); s = np.radians(sl)
    return np.clip(np.sin(el) * np.cos(s) + np.cos(el) * np.sin(s) * np.cos(az - (np.pi - asp) % (2 * np.pi) + np.pi * 0), 0, None)
stream = acc > 500; _, idx = ndi.distance_transform_edt(~stream, return_indices=True); hand = dem - dem[idx[0], idx[1]]
ridge = features.tpi(dem, 17) > 15; dist_ridge = ndi.distance_transform_edt(~ridge) * R
dsm = ndi.gaussian_filter(dem, 3)
B = {
 "scale": np.stack([mean(sl, 5), mean(sl, 15), features.relative_relief(dem, 5), features.relative_relief(dem, 33), features.tpi(dem, 5), features.tpi(dem, 33), features.tpi(dem, 65), features.curvature(dsm)]),
 "hydro": np.stack([hand, np.log1p((acc * R / 22.13) ** 0.4 * (np.sin(np.radians(np.clip(sl, 0.5, 80))) / 0.0896) ** 1.3), features.twi(ndi.uniform_filter(acc, 5), mean(sl, 5))]),
 "solar": np.stack([sunexp(180, 80), sunexp(180, 33)]),
 "other": np.stack([np.sqrt(np.clip(mean(sl ** 2, 9) - mean(sl, 9) ** 2, 0, None)), dist_ridge]),
}
B = {"ALL15 (all four families)": np.concatenate(list(B.values())), **B}
for k, v in B.items(): B[k] = np.nan_to_num(v.astype("float32"), nan=0.0, posinf=0, neginf=0)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry"); pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem)
inside = lambda xy: (xy[:, 0] >= bx0) & (xy[:, 0] <= bx1) & (xy[:, 1] >= by0) & (xy[:, 1] <= by1)
rows = {b: [] for b in B}; base_auc = []
for seed in range(5):
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=seed, valid=domain)
    allp = pd.concat([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; xy = np.array([(q.x, q.y) for q in allp.geometry])
    Xb = inventory.sample_stack(stack, tf, allp); ok = np.isfinite(Xb).all(1); ins = inside(xy) & ok
    rc = rowcol(tf, xy[:, 0], xy[:, 1]); rr, cc = np.clip(rc[0], 0, H - 1), np.clip(rc[1], 0, W - 1)
    g = (xy[ins, 0] // 3000).astype(int) * 100000 + (xy[ins, 1] // 3000).astype(int); yi = y[ins]; folds = list(GroupKFold(5).split(Xb[ins], yi, g))
    def cv(X):
        s = []
        for a_, b_ in folds: s.append(roc_auc_score(yi[b_], RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=seed).fit(X[a_], yi[a_]).predict_proba(X[b_])[:, 1]))
        return float(np.mean(s))
    b0 = cv(Xb[ins]); base_auc.append(b0)
    for name, arr in B.items(): rows[name].append(cv(np.c_[Xb[ins], arr[:, rr[ins], cc[ins]].T]) - b0)
    print("seed", seed, "n", int(ins.sum()), "baseline AUC", round(b0, 3), {n: round(v[-1], 3) for n, v in rows.items()}, flush=True)
sd = float(np.std(base_auc, ddof=1)); res = []
for name, d in rows.items():
    d = np.array(d); res.append(dict(block=name, layers=len(B[name]), baseline_auc=np.mean(base_auc), seed_sd=sd, mean_gain=d.mean(), gain_sd=d.std(ddof=1), seeds_positive=int((d > 0).sum()), admitted=bool(d.mean() > sd and (d > 0).all())))
out = pd.DataFrame(res).round(4); os.makedirs("a10/results", exist_ok=True); out.to_csv("a10/results/hazard_dem15.csv", index=False); print(out.to_string())
