"""A10: does more landslide data change the answer? The hazard model so far trains on the 216 inventory points inside the 0.3 degree study box (205 after de-duplication). The same inventory has about 1,070 points in the whole 1 degree tile.
Part 1, learning curve: baseline 14-feature Random Forest AUC (3 km spatial blocks, 5 seeds) as the number of positives grows from 100 to all of the tile.
Part 2, admission tests on the whole tile (same rule as A0: mean paired gain > sd of the baseline AUC over seeds AND positive in every seed): the 15 DEM-derived factors (A10 dem15), land cover, soil, geology and water.
Output: a10/results/hazard_tile_curve.csv, hazard_tile_admission.csv. Usage: PYTHONPATH=. python a10/a10_hazard_tile.py"""
import os, gc, numpy as np, pandas as pd
from pathlib import Path
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory, prep
BLK = int(os.environ.get("BLOCK", "3000")); SKIPCURVE = os.environ.get("SKIPCURVE") == "1"; SUF = "" if BLK == 3000 else f"_{BLK//1000}km"
TILE = (75.9999, 32.0001, 76.9999, 33.0); grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; R = C.RES
dem = np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"); print("terrain stack", stack.shape, flush=True)
acc = np.expm1(stack[names.index("flow_acc_log")]).astype("float32"); sl = features.slope_deg(dem).astype("float32")
E = {}                                                                     # extra layers, float32, computed one at a time
def add(name, a): E[name] = np.nan_to_num(np.asarray(a, "float32"), nan=0.0, posinf=0.0, neginf=0.0)
mean = lambda a, k: ndi.uniform_filter(a, size=k)
add("slope_m5", mean(sl, 5)); add("slope_m15", mean(sl, 15)); add("relief5", features.relative_relief(dem, 5)); add("relief33", features.relative_relief(dem, 33))
add("tpi5", features.tpi(dem, 5)); add("tpi33", features.tpi(dem, 33)); add("tpi65", features.tpi(dem, 65)); add("curv_smooth", features.curvature(ndi.gaussian_filter(dem, 3))); gc.collect()
stream = acc > 500; _, idx = ndi.distance_transform_edt(~stream, return_indices=True); add("hand", dem - dem[idx[0], idx[1]]); del idx, stream; gc.collect()
add("ls_factor", np.log1p((acc * R / 22.13) ** 0.4 * (np.sin(np.radians(np.clip(sl, 0.5, 80))) / 0.0896) ** 1.3)); add("twi5", features.twi(mean(acc, 5), mean(sl, 5)))
gy, gx = np.gradient(dem, R); asp = np.arctan2(-gx, gy); del gy, gx
def sun(el_deg): s = np.radians(sl); el = np.radians(el_deg); return np.clip(np.sin(el) * np.cos(s) + np.cos(el) * np.sin(s) * np.cos(np.pi - asp), 0, None)
add("sun_summer", sun(80)); add("sun_winter", sun(33)); del asp; gc.collect()
add("slope_rough9", np.sqrt(np.clip(mean(sl ** 2, 9) - mean(sl, 9) ** 2, 0, None))); add("dist_ridge", ndi.distance_transform_edt(~(features.tpi(dem, 17) > 15)) * R)
FAM = {"scale": ["slope_m5", "slope_m15", "relief5", "relief33", "tpi5", "tpi33", "tpi65", "curv_smooth"], "hydro": ["hand", "ls_factor", "twi5"], "solar": ["sun_summer", "sun_winter"], "other": ["slope_rough9", "dist_ridge"]}
FAM = {"ALL15 DEM": sum(FAM.values(), []), **FAM}; print("dem factors", len(E), flush=True)
LC = SOIL = GEO = WAT = None
import rasterio
from rasterio.warp import reproject, Resampling
wc = Path("data/raw/worldcover_tile.tif")
if wc.exists():
    lc = np.zeros((H, W), "uint8")
    with rasterio.open(wc) as src: reproject(rasterio.band(src, 1), lc, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.nearest)
    for k in (10, 20, 30, 40, 50, 60, 80, 90): E[f"lc{k}"] = (lc == k).astype("float32")
    FAM["landcover"] = [f"lc{k}" for k in (10, 20, 30, 40, 50, 60, 80, 90)]; del lc
sp = Path("data/raw/soilgrids_tile.npz")
if sp.exists():
    z = np.load(sp); FAM["soil"] = []
    for k in z.files:
        a = z[k].astype("float32"); out = np.full((H, W), np.nan, "float32"); h, w = min(H, a.shape[0]), min(W, a.shape[1]); out[:h, :w] = a[:h, :w]; add("soil_" + k, np.nan_to_num(out, nan=float(np.nanmedian(out)))); FAM["soil"].append("soil_" + k)
glp = Path("data/raw/hp_glim.geojson")
if glp.exists():
    import geopandas as gpd, rasterio.features
    g = gpd.read_file(glp).to_crs(C.CRS); cls = g["xx"].astype(str).str[:2]; areas = g.geometry.area.groupby(cls).sum(); FAM["geology"] = []
    for k in [k for k, v in (areas / areas.sum()).items() if v >= 0.01]:
        add("geo_" + k, rasterio.features.rasterize(((geom, 1) for geom in g.geometry[cls == k]), out_shape=(H, W), transform=tf, fill=0, dtype="uint8")); FAM["geology"].append("geo_" + k)
gsw = Path("data/raw/hp_gsw.tif")
if gsw.exists():
    occ = np.zeros((H, W), "uint8")
    with rasterio.open(gsw) as src: reproject(rasterio.band(src, 1), occ, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.nearest)
    wat = (occ >= 50) & (occ <= 100)
    if wat.any(): add("water", np.log1p(ndi.distance_transform_edt(~wat) * 30)); FAM["water"] = ["water"]
FAM = {"ALL (dem15+landcover+soil+geology+water)": sum([v for k, v in FAM.items() if k != "ALL15 DEM" and k in ("scale", "hydro", "solar", "other", "landcover", "soil", "geology", "water")], []), **FAM}
print({k: len(v) for k, v in FAM.items()}, flush=True)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry"); pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True); print("positives in the tile", len(pos), flush=True)
P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem); del m
def data(seed, npos=None):
    p = pos if npos is None else pos.sample(npos, random_state=seed).reset_index(drop=True)
    neg = inventory.sample_negatives(p, dem.shape, tf, n=len(p), seed=seed, valid=domain)
    allp = pd.concat([p, neg]); y = np.r_[np.ones(len(p)), np.zeros(len(neg))]; xy = np.array([(q.x, q.y) for q in allp.geometry])
    Xb = inventory.sample_stack(stack, tf, allp); ok = np.isfinite(Xb).all(1); rc = rowcol(tf, xy[:, 0], xy[:, 1]); rr, cc = np.clip(rc[0], 0, H - 1), np.clip(rc[1], 0, W - 1)
    g = (xy[ok, 0] // BLK).astype(int) * 100000 + (xy[ok, 1] // BLK).astype(int); return Xb[ok], y[ok], g, rr[ok], cc[ok]
def cv(X, y, g, seed, folds):
    return float(np.mean([roc_auc_score(y[b], RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=seed).fit(X[a], y[a]).predict_proba(X[b])[:, 1]) for a, b in folds]))
os.makedirs("a10/results", exist_ok=True)
curve = []
for n in (() if SKIPCURVE else (100, 200, 400, len(pos))):
    a = []
    for seed in range(5):
        X, y, g, rr, cc = data(seed, None if n == len(pos) else n); folds = list(GroupKFold(5).split(X, y, g)); a.append(cv(X, y, g, seed, folds))
    curve.append(dict(positives=n, auc_mean=np.mean(a), auc_sd=np.std(a, ddof=1))); print("curve", curve[-1], flush=True)
if curve: pd.DataFrame(curve).round(4).to_csv("a10/results/hazard_tile_curve.csv", index=False)
rows = {b: [] for b in FAM}; base = []
for seed in range(5):
    X, y, g, rr, cc = data(seed); folds = list(GroupKFold(5).split(X, y, g)); b0 = cv(X, y, g, seed, folds); base.append(b0)
    for name, cols in FAM.items(): rows[name].append(cv(np.c_[X, np.stack([E[c][rr, cc] for c in cols], 1)], y, g, seed, folds) - b0)
    print("seed", seed, "n", len(y), "baseline", round(b0, 3), {n: round(v[-1], 3) for n, v in rows.items()}, flush=True)
sd = float(np.std(base, ddof=1)); res = []
for name, d in rows.items():
    d = np.array(d); res.append(dict(block=name, layers=len(FAM[name]), baseline_auc=np.mean(base), seed_sd=sd, mean_gain=d.mean(), gain_sd=d.std(ddof=1), seeds_positive=int((d > 0).sum()), admitted=bool(d.mean() > sd and (d > 0).all())))
out = pd.DataFrame(res).round(4); out.to_csv(f"a10/results/hazard_tile_admission{SUF}.csv", index=False); print(out.to_string())
