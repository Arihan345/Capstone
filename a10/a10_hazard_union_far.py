"""VARIANT of a10_hazard_union.py: also scores each model on held-out points FAR from existing roads (>1000 m from any OSM road, positives and negatives alike) and NEAR roads (<=300 m). Tests whether the broader catalogues help where no road exists yet.
A10: does training on more landslide catalogues change the answer? Tile N32 E076, 14-terrain-feature Random Forest, 3 km spatial-block CV, 5 seeds.
Sources (one point per polygon, inside the polygon): INV = current inventory (deduplicated), GSI = GSI probable sites 2021 (17,120 polygons HP wide), B23 = Bhuvan 2023 post-monsoon layer (WMS-derived, merged polygons).
Models: M0 train INV; M1 train INV+GSI; M2 train INV+GSI+B23. Same negatives for all (random observed cells within 10 km of any positive, >=200 m from one). Each model is scored on held-out blocks, separately on INV, GSI and B23 positives against the held-out negatives.
Admission rule (as A0): mean paired gain over M0 > seed sd of the M0 AUC on that test set AND positive in every seed; and no loss on the INV test.
Output: a10/results/hazard_union_far_seeds.csv, hazard_union_far_summary.csv. Usage: PYTHONPATH=. python a10/a10_hazard_union.py"""
import os, numpy as np, pandas as pd, geopandas as gpd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory, prep
BLK = int(os.environ.get("BLOCK", "3000")); NSEED = int(os.environ.get("NSEED", "5"))
TILE = (75.9999, 32.0001, 76.9999, 33.0); grid.BBOX_WGS84 = TILE
dem, tf, stack, names = features.build_stack_buffered(C.RAW / prep.DEM_FILE); H, W = dem.shape
dem = np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"); print("stack", stack.shape, flush=True)
ext = (tf.c, tf.f + tf.e * H, tf.c + tf.a * W, tf.f)
def pts_from_polys(g):
    g = g.to_crs(C.CRS); g = gpd.GeoDataFrame(geometry=g.geometry.representative_point(), crs=C.CRS)
    return g.cx[ext[0]:ext[2], ext[1]:ext[3]].reset_index(drop=True)
inv = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry").to_crs(C.CRS); inv = gpd.GeoDataFrame(geometry=inv.geometry, crs=C.CRS).cx[ext[0]:ext[2], ext[1]:ext[3]].reset_index(drop=True)
gsi = pts_from_polys(gpd.read_file("data/raw/gsi_hp/gsi_probable_sites.gpkg")); b23 = pts_from_polys(gpd.read_file("data/raw/bhuvan/disaster_LS_HIMACHALPRADESH_2023.geojson"))
S = {"INV": inv, "GSI": gsi, "B23": b23}
for k in S:   # one per 30 m cell within a source
    r, c = rowcol(tf, S[k].geometry.x.values, S[k].geometry.y.values); S[k] = S[k].assign(_k=np.asarray(r) * 100000 + np.asarray(c)).drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
print({k: len(v) for k, v in S.items()}, flush=True)
allpos = pd.concat([gpd.GeoDataFrame(v.assign(src=k), crs=C.CRS) for k, v in S.items()], ignore_index=True)
P = np.c_[allpos.geometry.x, allpos.geometry.y]; pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem); del m
import json
from scipy.spatial import cKDTree
rd = json.load(open("data/raw/osm_roads_tile.json")); pts = []
for e in rd:
    c = np.array(e["coords"]); 
    if len(c) < 2: continue
    seg = gpd.GeoSeries(gpd.points_from_xy(c[:, 0], c[:, 1]), crs=4326).to_crs(C.CRS); q = np.c_[seg.x, seg.y]
    for i in range(len(q) - 1):
        n = max(int(np.hypot(*(q[i + 1] - q[i])) // 50), 1); pts.append(q[i] + (q[i + 1] - q[i]) * (np.arange(n)[:, None] / n))
    pts.append(q[-1:])
RT = cKDTree(np.vstack(pts)); print("road points", len(RT.data), flush=True)
MODELS = {"M0 INV": ["INV"], "M1 INV+GSI": ["INV", "GSI"], "M2 INV+GSI+B23": ["INV", "GSI", "B23"]}; TESTS = ["INV", "GSI", "B23"]; ZONES = {"all": lambda d: np.ones(len(d), bool), "far": lambda d: d > 1000, "near": lambda d: d <= 300}; rows = []
for seed in range(NSEED):
    neg = inventory.sample_negatives(allpos[["geometry"]], dem.shape, tf, n=len(allpos), seed=seed, valid=domain); neg = gpd.GeoDataFrame(geometry=neg.geometry, crs=C.CRS).assign(src="NEG")
    pool = pd.concat([allpos, neg], ignore_index=True); xy = np.c_[pool.geometry.x, pool.geometry.y]; X = inventory.sample_stack(stack, tf, pool); ok = np.isfinite(X).all(1)
    X, xy, src = X[ok], xy[ok], pool.src.values[ok]; y = (src != "NEG").astype(int); g = (xy[:, 0] // BLK).astype(int) * 100000 + (xy[:, 1] // BLK).astype(int)
    rdist = RT.query(xy)[0]; res = {(mn, t + "|" + z): [] for mn in MODELS for t in TESTS for z in ZONES}
    for a, b in GroupKFold(5).split(X, y, g):
        for mn, srcs in MODELS.items():
            ta = a[np.isin(src[a], srcs + ["NEG"])]; rf = RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=seed).fit(X[ta], y[ta])
            for t in TESTS:
                for z, fz in ZONES.items():
                    tb = b[np.isin(src[b], [t, "NEG"]) & fz(rdist[b])]
                    if (y[tb] == 1).sum() >= 5 and (y[tb] == 0).sum() >= 5: res[(mn, t + "|" + z)].append(roc_auc_score(y[tb], rf.predict_proba(X[tb])[:, 1]))
    for (mn, t), v in res.items():
        if v: rows.append(dict(seed=seed, model=mn, test=t, auc=float(np.mean(v)), n_pos=int((src == t.split("|")[0]).sum())))
    print("seed", seed, {f"{k[0][:2]}/{k[1]}": round(float(np.mean(v)), 3) for k, v in res.items() if v and "all" not in k[1]}, flush=True)
os.makedirs("a10/results", exist_ok=True); df = pd.DataFrame(rows); df.to_csv("a10/results/hazard_union_far_seeds.csv", index=False); out = []
for t in sorted(df.test.unique()):
    b0 = df[(df.model == "M0 INV") & (df.test == t)].set_index("seed").auc; sd = float(b0.std(ddof=1))
    for mn in MODELS:
        a = df[(df.model == mn) & (df.test == t)].set_index("seed").auc; d = (a - b0).values
        out.append(dict(test=t, model=mn, auc_mean=a.mean(), auc_sd=a.std(ddof=1), gain_vs_M0=d.mean(), seeds_positive=int((d > 0).sum()), m0_seed_sd=sd, passes_gain_rule=bool(mn != "M0 INV" and d.mean() > sd and (d > 0).all())))
out = pd.DataFrame(out).round(4); out.to_csv("a10/results/hazard_union_far_summary.csv", index=False); print(out.to_string())
