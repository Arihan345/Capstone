"""A8 item 2b: how optimistic is random cross-validation for the landslide model, and does the AUC survive larger spatial blocks?
Same inventory, features and Random Forest as run_pipeline.py. Block sizes 0.5 to 10 km (GroupKFold on grid-cell blocks), plus random StratifiedKFold; 3 negative-sampling seeds.
Reference: Kumar et al., Remote Sensing 17(2):213 (2025): random CV is biased upward by spatial autocorrelation. Output a8/results/spatial_cv.json / .md"""
import sys, json, numpy as np, geopandas as gpd
sys.path.insert(0, ".")
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from src import config as C, grid, features, inventory
dem, tf = grid.onto_grid(C.RAW / "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif"); rivers = gpd.read_file(C.RAW / "rivers.shp") if (C.RAW / "rivers.shp").exists() else None
if rivers is not None: rivers = rivers.to_crs(C.CRS)
stack, names = features.build_stack(dem, tf, rivers=rivers)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
pos = pos.cx[tf.c: tf.c + tf.a * dem.shape[1], tf.f + tf.e * dem.shape[0]: tf.f].reset_index(drop=True); Xp = inventory.sample_stack(stack, tf, pos)
mk = lambda s: RandomForestClassifier(300, n_jobs=1, class_weight="balanced", random_state=s)
def cv_auc(X, y, groups, seed):
    a = []
    sp = GroupKFold(5).split(X, y, groups) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    for tr, te in sp:
        if len(set(y[te])) < 2: continue
        a.append(roc_auc_score(y[te], mk(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))
    return a
BLOCKS = [None, 500, 1000, 2000, 3000, 5000, 10000]; res = {str(b): [] for b in BLOCKS}
for sd in range(3):
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=sd); X = np.vstack([Xp, inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(Xp)), np.zeros(len(neg))]
    xy = np.array([[p.x, p.y] for p in list(pos.geometry) + list(neg.geometry)]); ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
    for b in BLOCKS:
        g = None if b is None else (xy[:, 0] // b).astype(int) * 100000 + (xy[:, 1] // b).astype(int)
        res[str(b)] += cv_auc(X, y, g, sd)
    print("seed", sd, {k: round(float(np.mean(v)), 3) for k, v in res.items()}, flush=True)
out = {("random" if k == "None" else f"block_{k}m"): dict(auc_mean=float(np.mean(v)), auc_sd=float(np.std(v)), n_folds=len(v), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for k, v in res.items()}
out["n_positives"] = int(len(pos)); out["features"] = names; json.dump(out, open("a8/results/spatial_cv.json", "w"), indent=1)
md = ["| Validation | AUC mean | sd over folds and seeds | 95% range |", "|---|---|---|---|"] + [f"| {k} | {v['auc_mean']:.3f} | {v['auc_sd']:.3f} | {v['lo']:.3f} to {v['hi']:.3f} |" for k, v in out.items() if isinstance(v, dict)]
open("a8/results/spatial_cv.md", "w").write("\n".join(md)); print("\n".join(md))
