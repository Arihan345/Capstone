"""A10 variant of the A0 admission test: adds an ALL-NEW-LAYERS block (land cover 8 + soil 6 + geology 6 + water 1 = 21 layers together) to the same folds, seeds and baseline. Original docstring follows.
A0 admission test (data policy rule 4): a block of new layers stays in the hazard model only if held-out accuracy improves by more than the seed spread.
Test: landslides inside the study area, 3 km spatial blocks held out, five negative-sampling seeds, the SAME folds for both models, paired difference.
Blocks: landcover (ESA WorldCover one-hot, from data/raw/worldcover_tile.tif), soil (data/raw/soilgrids_tile.npz, from fetch_soil.py), geology (GLiM first-level lithology, data/raw/hp_glim.geojson from a6/clip_layers.py), water (log distance to permanent water, data/raw/hp_gsw.tif). Missing blocks are skipped.
Rule: admitted if mean paired AUC gain > the sd of the baseline AUC over seeds AND the gain is positive in every seed. A block needed by a stakeholder lens is kept regardless;
the report states which rule kept it. Output: a10/results/hazard_all.csv and a printed table.   Usage: python a0_admission.py"""
import os, numpy as np, pandas as pd
from pathlib import Path
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from pyproj import Transformer
from src import config as C, grid, features, inventory, prep
TILE = (75.9999, 32.0001, 76.9999, 33.0); grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; print("terrain stack", stack.shape, flush=True)
blocks = {}
wc = Path("data/raw/worldcover_tile.tif")
if wc.exists():
    import rasterio
    from rasterio.warp import reproject, Resampling
    lc = np.zeros((H, W), "uint8")
    with rasterio.open(wc) as src: reproject(rasterio.band(src, 1), lc, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.nearest)
    blocks["landcover"] = np.stack([(lc == k).astype("float32") for k in (10, 20, 30, 40, 50, 60, 80, 90)])
sp = Path("data/raw/soilgrids_tile.npz")
if sp.exists():
    z = np.load(sp); arrs = []
    for k in z.files:
        a = z[k].astype("float32"); out = np.full((H, W), np.nan, "float32"); h, w = min(H, a.shape[0]), min(W, a.shape[1]); out[:h, :w] = a[:h, :w]; arrs.append(np.nan_to_num(out, nan=float(np.nanmedian(out))))
    blocks["soil"] = np.stack(arrs)

glp = Path("data/raw/hp_glim.geojson")                       # GLiM lithology (first-level class), rasterised onto the tile grid
if glp.exists():
    import geopandas as gpd, rasterio.features
    g = gpd.read_file(glp).to_crs(C.CRS); cls = g["xx"].astype(str).str[:2]; areas = g.geometry.area.groupby(cls).sum(); keep = [k for k, v in (areas / areas.sum()).items() if v >= 0.01]
    print("GLiM classes kept (>=1% of the box):", keep, flush=True); layers = []
    for k in keep:
        sel = g.geometry[cls == k]
        layers.append(rasterio.features.rasterize(((geom, 1) for geom in sel), out_shape=(H, W), transform=tf, fill=0, dtype="uint8").astype("float32"))
    blocks["geology"] = np.stack(layers)
gsw = Path("data/raw/hp_gsw.tif")                            # distance to permanent water (JRC occurrence of 50% or more)
if gsw.exists():
    import rasterio
    from rasterio.warp import reproject, Resampling
    occ = np.zeros((H, W), "uint8")
    with rasterio.open(gsw) as src: reproject(rasterio.band(src, 1), occ, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.nearest)
    water = (occ >= 50) & (occ <= 100); print("permanent water cells in the tile:", int(water.sum()), flush=True)
    blocks["water"] = np.log1p(ndi.distance_transform_edt(~water) * 30).astype("float32")[None] if water.any() else None
    if blocks["water"] is None: del blocks["water"]
blocks = {"ALL (landcover+soil+geology+water)": np.concatenate(list(blocks.values())), **blocks}
if not blocks: raise SystemExit("no extra data blocks found (run fetch_worldcover.py / fetch_soil.py)")
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry"); pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem)
tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True); bx0, by0 = tr.transform(76.15, 32.05); bx1, by1 = tr.transform(76.45, 32.35)
inside = lambda xy: (xy[:, 0] >= bx0) & (xy[:, 0] <= bx1) & (xy[:, 1] >= by0) & (xy[:, 1] <= by1)
rows = {b: [] for b in blocks}; base_auc = []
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
    for name, arr in blocks.items(): rows[name].append(cv(np.c_[Xb[ins], arr[:, rr[ins], cc[ins]].T]) - b0)
    perseed = globals().setdefault("perseed", []); perseed.append((seed, b0, {n: v[-1] + b0 for n, v in rows.items()}))
    print("seed", seed, "baseline AUC", round(b0, 3), {n: round(v[-1], 3) for n, v in rows.items()}, flush=True)
sd = float(np.std(base_auc, ddof=1)); res = []
for name, d in rows.items():
    d = np.array(d); res.append(dict(block=name, layers=len(blocks[name]), baseline_auc=np.mean(base_auc), seed_sd=sd, mean_gain=d.mean(), gain_sd=d.std(ddof=1), seeds_positive=int((d > 0).sum()), admitted=bool(d.mean() > sd and (d > 0).all())))
out = pd.DataFrame(res).round(4); os.makedirs("a10/results", exist_ok=True); out.to_csv("a10/results/hazard_all.csv", index=False); print(out.to_string()); print("\nA block that fails stays out of the hazard model unless a stakeholder lens needs it; the report says which rule applied.")
