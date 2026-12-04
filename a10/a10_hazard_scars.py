"""A10: train and test the landslide hazard model with Sentinel-derived scars as extra labels.
Label sets: INV = recorded landslides inside the study area (as in A0; reporting-biased, dense near roads); SCAR = Sentinel-2 scars 2021-2025 (map-derived, over the whole Sentinel box).
Models (14 terrain features, random forest, same settings as the hazard model): M0 = INV only (current model); M1 = SCAR only; M2 = INV + SCAR pooled.
Test: 3 km spatial blocks hashed to 5 folds (same folds for every model; test points never share a block with training points), 5 seeds (different negatives and fold hash). Every model is scored on BOTH test sets: INV test (study area) and SCAR test (observed Sentinel cells).
Scar points are thinned to one per 3x3 block of cells; scar negatives are random observed eligible cells at least 5 cells from any scar.
Rule fixed before the final run: M2 replaces M0 as hazard model only if (a) its AUC on the SCAR test beats M0 by more than the seed sd of M0 in every seed, and (b) its AUC on the INV test is not lower than M0 by more than that seed sd.
Usage: PYTHONPATH=. python a10/a10_hazard_scars.py     (needs a10/results/scar_labels.npz from a10_scar_labels.py)"""
import os, sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from rasterio.transform import rowcol
from pyproj import Transformer
from src import config as C, grid, features, inventory, prep
sys.path.insert(0, "a1"); import a1_rsf as S
grid.BBOX_WGS84 = (75.9999, 32.0001, 76.9999, 33.0)
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape; print("terrain stack", stack.shape, names, flush=True)
Ly = S.load_layers(); L = np.load("a10/results/scar_labels.npz"); tr_xy = lambda r, c: (Ly.transform.c + (c + .5) * 30, Ly.transform.f - (r + .5) * 30)
sx, sy = tr_xy(L["rows"], L["cols"]); ox, oy = tr_xy(L["obs_rows"], L["obs_cols"]); print("scar cells", len(sx), "observed cells", len(ox), flush=True)
pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry"); pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
P = np.array([[q.x, q.y] for q in pos.geometry]); pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem)
tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True); bx0, by0 = tr.transform(76.15, 32.05); bx1, by1 = tr.transform(76.45, 32.35)
inside = lambda xy: (xy[:, 0] >= bx0) & (xy[:, 0] <= bx1) & (xy[:, 1] >= by0) & (xy[:, 1] <= by1)
def feat(xy):
    r, c = rowcol(tf, xy[:, 0], xy[:, 1]); r, c = np.clip(r, 0, H - 1), np.clip(c, 0, W - 1); return stack[:, r, c].T
def fold_of(xy, salt, k=5):
    b = (xy[:, 0] // 3000).astype(np.int64) * 73856093 ^ (xy[:, 1] // 3000).astype(np.int64) * 19349663 ^ (salt * 83492791)
    return np.abs(b) % k
# scars thinned to one per 3x3 block
sr, sc = L["rows"], L["cols"]; keep = {}; rng0 = np.random.default_rng(0)
for i in rng0.permutation(len(sr)): keep.setdefault((sr[i] // 3, sc[i] // 3), i)
ti = np.array(sorted(keep.values())); SC = np.c_[sx[ti], sy[ti]]; print("scar points after thinning", len(SC), "patches", len(np.unique(L["patch"][ti])), flush=True)
OBS = np.c_[ox, oy]; scar_mask = np.zeros((Ly.raw.shape), bool); scar_mask[sr, sc] = True; near_scar = ndi.binary_dilation(scar_mask, iterations=5)
obs_ok = ~near_scar[L["obs_rows"], L["obs_cols"]]
IV = np.array([[q.x, q.y] for q in pos.geometry]); IV = IV[inside(IV)]; IV = IV[np.isfinite(feat(IV)).all(1)]; print("inventory points in study area", len(IV), flush=True)
def auc(y, s): return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan
rows = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    negI = inventory.sample_negatives(pos, dem.shape, tf, n=len(IV) * 2, seed=seed, valid=domain); NI = np.array([[q.x, q.y] for q in negI.geometry]); NI = NI[inside(NI)]
    NI = NI[np.isfinite(feat(NI)).all(1)][:len(IV)]
    k = rng.choice(np.where(obs_ok)[0], min(len(SC), obs_ok.sum()), replace=False); NS = OBS[k]; NS = NS[np.isfinite(feat(NS)).all(1)]
    sets = dict(INV=(IV, NI), SCAR=(SC[np.isfinite(feat(SC)).all(1)], NS))
    XY = {n: np.vstack([p, q]) for n, (p, q) in sets.items()}; Y = {n: np.r_[np.ones(len(p)), np.zeros(len(q))] for n, (p, q) in sets.items()}; X = {n: feat(XY[n]) for n in sets}; F = {n: fold_of(XY[n], seed) for n in sets}
    res = {(mdl, tst): [] for mdl in ("M0", "M1", "M2") for tst in ("INV", "SCAR")}
    for f in range(5):
        tr_ = {n: F[n] != f for n in sets}; te_ = {n: F[n] == f for n in sets}
        trainsets = dict(M0=["INV"], M1=["SCAR"], M2=["INV", "SCAR"])
        for mdl, ns in trainsets.items():
            Xt = np.vstack([X[n][tr_[n]] for n in ns]); yt = np.r_[tuple(Y[n][tr_[n]] for n in ns)]
            if len(np.unique(yt)) < 2: continue
            rf = RandomForestClassifier(300, n_jobs=2, class_weight="balanced", random_state=seed).fit(Xt, yt)
            for tst in ("INV", "SCAR"):
                if te_[tst].sum() > 4 and len(np.unique(Y[tst][te_[tst]])) == 2: res[(mdl, tst)].append(auc(Y[tst][te_[tst]], rf.predict_proba(X[tst][te_[tst]])[:, 1]))
    for (mdl, tst), v in res.items(): rows.append(dict(seed=seed, model=mdl, test=tst, auc=float(np.mean(v)) if v else np.nan, folds=len(v)))
    print("seed", seed, {f"{a}->{b}": round(float(np.mean(v)), 3) if v else None for (a, b), v in res.items()}, flush=True)
df = pd.DataFrame(rows); os.makedirs("a10/results", exist_ok=True); df.to_csv("a10/results/hazard_scars_seeds.csv", index=False)
tab = df.groupby(["model", "test"]).auc.agg(["mean", "std", "min", "max"]).round(3); print(tab.to_string()); tab.to_csv("a10/results/hazard_scars_summary.csv")
piv = df.pivot_table(index="seed", columns=["model", "test"], values="auc"); sd0 = float(piv[("M0", "INV")].std(ddof=1)); out = {}
d_scar = piv[("M2", "SCAR")] - piv[("M0", "SCAR")]; d_inv = piv[("M2", "INV")] - piv[("M0", "INV")]
out = dict(seed_sd_M0_INV=round(sd0, 4), gain_SCAR_M2_vs_M0=[round(float(x), 3) for x in d_scar], gain_INV_M2_vs_M0=[round(float(x), 3) for x in d_inv],
           rule_a=bool((d_scar > sd0).all()), rule_b=bool(d_inv.mean() > -sd0), admitted=bool((d_scar > sd0).all() and d_inv.mean() > -sd0), n_scar_points=int(len(SC)), n_inv_points=int(len(IV)))
print(json.dumps(out, indent=1)); json.dump(out, open("a10/results/hazard_scars_rule.json", "w"), indent=1)
