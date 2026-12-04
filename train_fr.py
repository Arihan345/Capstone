"""Frequency-ratio (FR) baseline for landslide hazard under the SAME 3 km spatial CV and negative draws as train_hazard.py.
FR per factor class = (share of landslide points in the class) / (share of all sampled points in the class); the hazard index is the sum over factors.
Classes: 10 quantile bins fitted on the training fold only. Usage: python train_fr.py -> models/fr_baseline.json"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from src import config as C, grid, features, inventory, prep

class FR:
    def __init__(s, bins=10): s.bins = bins
    def fit(s, X, y):
        s.edges, s.tab = [], []
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, s.bins + 1)[1:-1])); b = np.digitize(X[:, j], e); k = len(e) + 1
            pos = np.bincount(b[y == 1], minlength=k) / max((y == 1).sum(), 1); allc = np.bincount(b, minlength=k) / len(y)
            s.edges.append(e); s.tab.append(np.where(allc > 0, pos / np.maximum(allc, 1e-9), 0.0))
        return s
    def score(s, X): return sum(s.tab[j][np.digitize(X[:, j], s.edges[j])] for j in range(X.shape[1]))
    def predict_proba(s, X): sc = s.score(X); return np.c_[1 - sc, sc]

dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
pos = pos.cx[tf.c: tf.c + tf.a * dem.shape[1], tf.f + tf.e * dem.shape[0]: tf.f].reset_index(drop=True)
rows = []
for seed in range(5):
    neg = inventory.sample_negatives(pos, dem.shape, tf, n=len(pos), seed=seed)
    X = np.vstack([inventory.sample_stack(stack, tf, pos), inventory.sample_stack(stack, tf, neg)]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    xy = np.vstack([[(q.x, q.y) for q in pos.geometry], [(q.x, q.y) for q in neg.geometry]]); ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
    g = (xy[:, 0] // 3000).astype(int) * 100000 + (xy[:, 1] // 3000).astype(int)
    for kind, bins in (("FR, 10 classes", 10), ("FR, 5 classes", 5)):
        aucs = []; rnd = []
        for tr, te in GroupKFold(5).split(X, y, g):
            if len(set(y[te])) < 2: continue
            aucs.append(roc_auc_score(y[te], FR(bins).fit(X[tr], y[tr]).score(X[te])))
        rows.append(dict(seed=seed, model=kind, auc=float(np.mean(aucs))))
    # random (non-spatial) split for the same FR, to show how much a random split flatters it
    from sklearn.model_selection import StratifiedKFold
    a = [roc_auc_score(y[te], FR(10).fit(X[tr], y[tr]).score(X[te])) for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
    rows.append(dict(seed=seed, model="FR, 10 classes, RANDOM split", auc=float(np.mean(a))))
df = pd.DataFrame(rows); s = df.groupby("model").auc.agg(["mean", "std"]).round(3); print(s)
json.dump({m: dict(auc_mean=float(r["mean"]), auc_sd_over_seeds=float(r["std"])) for m, r in s.iterrows()}, open("models/fr_baseline.json", "w"), indent=1)
