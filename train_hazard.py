"""Train and evaluate the landslide-hazard model, and write the model files the web demo and router use.
Usage: python train_hazard.py     (about a minute)
Writes: models/hazard_rf.pkl, models/hazard_metrics.json, models/MODEL_CARD.md"""
import json, time, joblib, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier
from src import config as C, grid, features, inventory, model, prep

t0 = time.time()
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
pos = pos.cx[tf.c: tf.c + tf.a * dem.shape[1], tf.f + tf.e * dem.shape[0]: tf.f].reset_index(drop=True)
print(len(pos), "recorded landslides inside the study area;", len(names), "features")
rs = []
for seed in range(5):                      # five different random draws of the non-landslide points
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=seed)
    X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    xy = np.vstack([[(q.x, q.y) for q in pos.geometry], [(q.x, q.y) for q in neg.geometry]])
    ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
    g = (xy[:, 0] // 3000).astype(int) * 100000 + (xy[:, 1] // 3000).astype(int)   # 3 km spatial blocks
    for name, mk in {"rf": lambda: RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed),
                     "xgb": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="auc", random_state=seed)}.items():
        P = np.zeros(len(y)); aucs = []
        for tr, te in GroupKFold(5).split(X, y, g):
            if len(set(y[te])) < 2: continue
            m = mk().fit(X[tr], y[tr]); P[te] = m.predict_proba(X[te])[:, 1]; aucs.append(roc_auc_score(y[te], P[te]))
        rs.append(dict(seed=seed, model=name, auc=float(np.mean(aucs)), pr_auc=float(average_precision_score(y, P)), brier=float(brier_score_loss(y, P))))
        print(rs[-1])
import pandas as pd
df = pd.DataFrame(rs); summ = df.groupby("model")[["auc", "pr_auc", "brier"]].agg(["mean", "std"]).round(3)
print(summ)
# final model on seed-0 sample, trained on everything
neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=0)
X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
ok = np.isfinite(X).all(1)
final = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=0).fit(X[ok], y[ok])
joblib.dump({"model": final, "features": names}, "models/hazard_rf.pkl")
imp = sorted(zip(names, final.feature_importances_), key=lambda t: -t[1])
out = dict(n_landslides=int(len(pos)), n_features=len(names), features=names,
           spatial_cv={m: {k: {"mean": float(summ.loc[m, (k, "mean")]), "std": float(summ.loc[m, (k, "std")])} for k in ("auc", "pr_auc", "brier")} for m in ("rf", "xgb")},
           importances=[(n, round(float(v), 3)) for n, v in imp], trained_on=f"{int(ok.sum())} samples ({int(y[ok].sum())} landslide, {int((1-y[ok]).sum())} non-landslide)")
json.dump(out, open("models/hazard_metrics.json", "w"), indent=1)
card = f"""# Landslide hazard model (Random Forest)
**Task:** predict the chance that a 30 m cell resembles recorded landslide locations (susceptibility, 0 to 1).
**Training data:** {out['n_landslides']} recorded landslides inside the study area (76.15 to 76.45 E, 32.05 to 32.35 N) and an equal number of random non-landslide points at least 200 m away; Copernicus 30 m DEM.
**Features ({len(names)}):** {', '.join(names)}.
**Evaluation:** 5-fold cross-validation with 3 km spatial blocks (no nearby points in both train and test), repeated over five random draws of the non-landslide points.

| Model | AUC | PR-AUC | Brier |
|---|---|---|---|
""" + "\n".join(f"| {m.upper()} | {out['spatial_cv'][m]['auc']['mean']:.3f} ± {out['spatial_cv'][m]['auc']['std']:.3f} | {out['spatial_cv'][m]['pr_auc']['mean']:.3f} ± {out['spatial_cv'][m]['pr_auc']['std']:.3f} | {out['spatial_cv'][m]['brier']['mean']:.3f} ± {out['spatial_cv'][m]['brier']['std']:.3f} |" for m in ("rf", "xgb")) + f"""

**Top features:** {', '.join(f'{n} ({v})' for n, v in out['importances'][:5])}.
**Limits:** the inventory is denser near roads and settlements (reporting bias); non-landslide points are random, not surveyed; susceptibility is not a probability of failure per year; no rainfall input yet.
"""
open("models/MODEL_CARD.md", "w").write(card); print(card); print("done", round(time.time() - t0), "s")
