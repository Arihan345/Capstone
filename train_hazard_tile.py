"""Train the landslide-hazard model on the whole Copernicus tile (about 94 x 111 km) instead of only the study area.
All 1073 recorded landslides inside the tile are used (study area alone has 205). Negatives are random cells within 10 km of a
recorded landslide (the surveyed domain) so that unmapped wilderness is not counted as 'safe'.
Writes: models/hazard_rf.pkl, models/hazard_metrics.json, models/MODEL_CARD.md, models/lsm_tile.npy (hazard raster on the study grid)
Usage: python train_hazard_tile.py"""
import json, time, joblib, numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier
from src import config as C, grid, features, inventory, prep
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
TILE = (75.9999, 32.0001, 76.9999, 33.0)
study_dem, study_tf, study_stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE)   # study grid first (default bbox)
grid.BBOX_WGS84 = TILE
dem, tf, stack, names2 = features.build_stack_buffered(C.RAW / prep.DEM_FILE); log("tile grid", dem.shape)
assert names == names2; log("tile features built", stack.shape)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
H, W = dem.shape
x1, y1 = tf.c + tf.a * W, tf.f + tf.e * H
pos = pos.cx[tf.c:x1, y1:tf.f].reset_index(drop=True); log(len(pos), "landslides in tile")
P = np.array([[q.x, q.y] for q in pos.geometry])
from rasterio.transform import rowcol
pr, pc = rowcol(tf, P[:, 0], P[:, 1]); mask = np.zeros(dem.shape, bool); mask[np.clip(pr, 0, H-1), np.clip(pc, 0, W-1)] = True
domain = (ndi.distance_transform_edt(~mask) * 30 <= 10000) & np.isfinite(dem)
sx0, sy0, sx1, sy1 = study_tf.c, study_tf.f + study_tf.e * study_dem.shape[0], study_tf.c + study_tf.a * study_dem.shape[1], study_tf.f
inside = lambda xy: (xy[:, 0] >= sx0) & (xy[:, 0] <= sx1) & (xy[:, 1] >= sy0) & (xy[:, 1] <= sy1)
rows, auc_s = [], []
for seed in range(5):
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=seed, valid=domain)
    X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    xy = np.vstack([P, [(q.x, q.y) for q in neg.geometry]]); ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
    g = (xy[:, 0] // 3000).astype(int) * 100000 + (xy[:, 1] // 3000).astype(int)
    for name, mk in {"rf": lambda: RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed),
                     "xgb": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="auc", random_state=seed)}.items():
        Pp = np.zeros(len(y)); aucs = []
        for tr, te in GroupKFold(5).split(X, y, g):
            m = mk().fit(X[tr], y[tr]); Pp[te] = m.predict_proba(X[te])[:, 1]; aucs.append(roc_auc_score(y[te], Pp[te]))
        out = dict(seed=seed, model=name, auc=float(np.mean(aucs)), pr_auc=float(average_precision_score(y, Pp)), brier=float(brier_score_loss(y, Pp)))
        # geographic transfer: train outside the study area, test inside it
        ins = inside(xy); m = mk().fit(X[~ins], y[~ins]); out["transfer_auc"] = float(roc_auc_score(y[ins], m.predict_proba(X[ins])[:, 1])); out["n_test_inside"] = int(ins.sum())
        rows.append(out); log(out)
df = pd.DataFrame(rows); summ = df.groupby("model")[["auc", "pr_auc", "brier", "transfer_auc"]].agg(["mean", "std"]); log("\n" + summ.round(3).to_string())
neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=0, valid=domain)
X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; ok = np.isfinite(X).all(1)
final = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=0).fit(X[ok], y[ok])
joblib.dump({"model": final, "features": names}, "models/hazard_rf.pkl")
n, h, w = study_stack.shape; lsm = final.predict_proba(np.nan_to_num(study_stack.reshape(n, -1).T))[:, 1].reshape(h, w).astype("float32")
np.save("models/lsm_tile.npy", lsm)
imp = sorted(zip(names, final.feature_importances_), key=lambda t: -t[1])
res = dict(n_landslides=int(len(pos)), n_features=len(names), features=names, trained_on=f"{int(ok.sum())} samples ({int(y[ok].sum())} landslide, {int((1-y[ok]).sum())} non-landslide)",
           spatial_cv={m: {k: {"mean": float(summ.loc[m, (k, "mean")]), "std": float(summ.loc[m, (k, "std")])} for k in ("auc", "pr_auc", "brier", "transfer_auc")} for m in ("rf", "xgb")},
           importances=[(a, round(float(b), 3)) for a, b in imp], n_test_inside=int(df.n_test_inside.mean()))
json.dump(res, open("models/hazard_metrics.json", "w"), indent=1)
f = lambda m, k: f"{res['spatial_cv'][m][k]['mean']:.3f} ± {res['spatial_cv'][m][k]['std']:.3f}"
card = f"""# Landslide hazard model (Random Forest)
**Task:** score each 30 m cell by how much it resembles recorded landslide locations (susceptibility, 0 to 1).
**Training data:** {res['n_landslides']} recorded landslides inside the Copernicus 30 m DEM tile (76.0 to 77.0 E, 32.0 to 33.0 N, mostly Chamba and Kangra), plus an equal number of random non-landslide cells within 10 km of a recorded landslide and at least 200 m from one.
**Features ({len(names)}):** {', '.join(names)}.
**Evaluation (five random draws of non-landslide points):**

| Model | Spatial-block AUC | PR-AUC | Brier | Transfer AUC (train outside study area, test inside) |
|---|---|---|---|---|
| RF | {f('rf','auc')} | {f('rf','pr_auc')} | {f('rf','brier')} | {f('rf','transfer_auc')} |
| XGB | {f('xgb','auc')} | {f('xgb','pr_auc')} | {f('xgb','brier')} | {f('xgb','transfer_auc')} |

Spatial-block AUC uses 5-fold cross-validation with 3 km blocks, so nearby points are never in both train and test. Transfer AUC trains without any point inside the Dharamshala study area and tests on the points inside it (about {res['n_test_inside']} samples).
**Top features:** {', '.join(f'{a} ({b})' for a, b in res['importances'][:5])}.
**Limits:** inventories are denser near roads and settlements; non-landslide points are random cells inside the surveyed domain, not surveyed absences; the score is relative susceptibility, not a yearly failure probability; no rainfall, geology or land-cover input yet.
"""
open("models/MODEL_CARD.md", "w").write(card); log("done"); print(card)
