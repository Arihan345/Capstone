"""A9: hindcast check of the hazard map against real road damage.
Input: a CSV with columns lat,lon (one row per damaged road location, e.g. from the Aug 2023 monsoon damage lists of HP PWD / HPSDMA / NHAI / news with coordinates).
Output: AUC of the hazard value at the damage points against 5,000 random points in the study area, hit rate in the top 10/20 percent hazard cells, and the share of damage points inside the study area.
Usage: PYTHONPATH=.:a1:a2:a3:a7 python a9/a9_hindcast.py damage.csv     |    python a9/a9_hindcast.py --selftest"""
import sys, json, numpy as np, pandas as pd
sys.path[:0] = ['.', 'a1', 'a2', 'a3', 'a7']
import twin as TW
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
def run(df, T):
    tr = Transformer.from_crs(4326, 32643, always_xy=True); x, y = tr.transform(df["lon"].values, df["lat"].values)
    p = T.Ly.lsm if T.Ly.lsm is not None else T.p; H, W = p.shape; c = ((x - T.Ly.transform.c) / 30).astype(int); r = ((T.Ly.transform.f - y) / 30).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H); print(f"{ok.sum()} of {len(df)} damage points inside the study area")
    if ok.sum() < 5: print("too few points for a hazard check"); return
    v = p[r[ok], c[ok]].astype(float); rng = np.random.default_rng(0); rr = rng.integers(0, H, 5000); cc = rng.integers(0, W, 5000); w = p[rr, cc].astype(float)
    auc = roc_auc_score(np.r_[np.ones(len(v)), np.zeros(len(w))], np.r_[v, w]); q80, q90 = np.percentile(w, 80), np.percentile(w, 90)
    out = dict(n_inside=int(ok.sum()), auc=float(auc), share_in_top20pct=float((v >= q80).mean()), share_in_top10pct=float((v >= q90).mean())); json.dump(out, open("a9/hindcast.json", "w"), indent=1); print(out)
if __name__ == "__main__":
    T = TW.Twin("baseline")
    if "--selftest" in sys.argv:
        p = T.p; H, W = p.shape; rng = np.random.default_rng(1); r = rng.integers(0, H, 40000); c = rng.integers(0, W, 40000); w = p[r, c] ** 2; i = rng.choice(40000, 60, p=w / w.sum())
        x = T.Ly.transform.c + (c[i] + .5) * 30; y = T.Ly.transform.f - (r[i] + .5) * 30; lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(x, y); run(pd.DataFrame(dict(lat=lat, lon=lon)), T)
    else: run(pd.read_csv(sys.argv[1]), T)
