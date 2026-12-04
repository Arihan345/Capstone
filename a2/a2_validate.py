"""A2 validation: does expected damage along real roads rank roads the way recorded damage does?
Cuts every OSM road into 1 km segments, computes expected events (sum of p*step along the segment, using the held-out per-fold hazard map for the segment's quadrant)
and compares with recorded failures within 150 m of the segment (Spearman rank correlation, and AUC for 'segment has at least one failure').
Two record sources:
  --damage data/raw/damage_records.csv   real PWD/SDMA damage or closure records (columns lon, lat [, count]); this is the acceptance test of the scope.
  default (proxy)                        the landslide inventory points (data/raw/hp_landslides.csv). This is only a proxy: inventories are mostly built from road surveys,
                                         so they record landslides where roads are. It tests hazard ranking along roads, not repair cost.
Baselines: mean slope of the segment, and segment length alone. Hazard must beat both to count as information.
Usage: python a2_validate.py [--damage CSV]"""
import sys, json, argparse, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "."]
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from pyproj import Transformer
import a1_roadnet as RN, a1_rsf as S
from src import config as C
ap = argparse.ArgumentParser(); ap.add_argument("--damage", default=None); ap.add_argument("--osm", default="data/raw/osm_roads_tile.json"); ap.add_argument("--out", default="a2_out"); ap.add_argument("--radius", type=float, default=150.0); a = ap.parse_args()
import os; os.makedirs(a.out, exist_ok=True)
Ly = S.load_layers(); _f = np.load("models/tile_lsm_folds.npz"); folds = {k: _f[k] for k in _f.files}; net = RN.RoadNet(a.osm); tf = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
if a.damage:
    d = pd.read_csv(a.damage); w = d["count"].values if "count" in d else np.ones(len(d)); src = f"damage records ({len(d)} rows)"
else:
    d = pd.read_csv("data/raw/hp_landslides.csv"); d = d[(d.lon.between(76, 77)) & (d.lat.between(32, 33))]; w = np.ones(len(d)); src = f"landslide inventory as PROXY ({len(d)} points in the tile)"
x, y = tf.transform(d.lon.values, d.lat.values); tree = cKDTree(np.c_[x, y]); rows = []
bounds = np.searchsorted(net.wid, np.arange(len(net.ways) + 1))      # ways are stored contiguously, so each road is a slice
for wi, way in enumerate(net.ways):
    sl = slice(bounds[wi], bounds[wi + 1]); ll = net.lonlat_all[sl]; xy = net.xy_all[sl]; qd = RN.quadrant(ll[:, 0], ll[:, 1])
    if len(set(qd)) > 1 or len(xy) < 2: continue
    q = int(qd[0]); lsm = folds[f"lsm_q{q}"]; seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 500: continue
    for k, s0 in enumerate(np.arange(0, s[-1] - 500, 1000.0)):
        t = np.arange(s0, min(s0 + 1000, s[-1]), 30.0); px = np.interp(t, s, xy[:, 0]); py = np.interp(t, s, xy[:, 1])
        c = np.clip(((px - Ly.transform.c) / 30).astype(int), 0, lsm.shape[1] - 1); r = np.clip(((Ly.transform.f - py) / 30).astype(int), 0, lsm.shape[0] - 1)
        near = set(i for lst in tree.query_ball_point(np.c_[px, py], a.radius) for i in lst)
        rows.append(dict(road=way["id"], quad=q, km=len(t) * 0.03, expected_events=float(lsm[r, c].sum() * 0.03), mean_p=float(lsm[r, c].mean()), mean_slope=float(Ly.slope[r, c].mean()), failures=float(w[list(near)].sum()) if near else 0.0))
df = pd.DataFrame(rows); df.to_csv(f"{a.out}/validate_segments.csv", index=False); print(src, "->", len(df), "road segments of ~1 km")
def rho(a_, b_): 
    return spearmanr(a_, b_).statistic if len(a_) > 10 and np.std(a_) > 0 and np.std(b_) > 0 else np.nan
def auc(score, y): 
    return roc_auc_score(y > 0, score) if 0 < (y > 0).sum() < len(y) else np.nan
res = []
for q in [None, 0, 1, 2, 3]:
    d_ = df if q is None else df[df.quad == q]
    if len(d_) < 30: continue
    res.append(dict(quad="all" if q is None else q, segments=len(d_), with_failure=int((d_.failures > 0).sum()), spearman_hazard=rho(d_.expected_events, d_.failures), spearman_p=rho(d_.mean_p, d_.failures), spearman_slope=rho(d_.mean_slope, d_.failures), spearman_length_only=rho(d_.km, d_.failures),
                    auc_hazard=auc(d_.expected_events, d_.failures), auc_slope=auc(d_.mean_slope, d_.failures)))
out = pd.DataFrame(res).round(3); out.to_csv(f"{a.out}/validate_summary.csv", index=False); print(out.to_string())
print("\nHazard counts as information only if its rank correlation and AUC exceed the slope-only baseline in most quadrants. The proxy is biased toward roads; real damage records replace it via --damage.")
