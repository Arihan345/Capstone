"""A10: does the gain from water and geology survive when a whole Himachal district is held out? Same protocol as a6/a6_district_holdout.py (four tiles pooled, each district held out in turn,
5 negative draws, Random Forest), with four feature sets: the 14 terrain features, +water (log distance to permanent water, JRC occurrence >= 50 percent), +geology (GLiM first-level classes with >= 1 percent of the HP area, one-hot), +both.
Distance to water is measured from each point to the nearest water pixel anywhere in the four-tile region (no tile-edge effect). Points outside the water raster (south of 30.3 N) are dropped from every variant so the comparison stays paired.
Output: a10/results/district_wg_seeds.csv, district_wg_summary.csv.   Usage: PYTHONPATH=. python a10/a10_district_holdout_wg.py [seeds=5]"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "a5")); sys.path.insert(0, str(ROOT / "a6"))
import geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from shapely.geometry import Point
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
from src import config as C
import a5_hazard_transfer as HT
from a6_district_holdout import districts
t0 = time.time()
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5; D = districts(); print("districts:", sorted(D.district), flush=True)
tiles = [HT.load_tile(C.RAW / "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif", (75.9999, 32.0001, 76.9999, 33.0), "N32E076")]
for t, (lat0, lon0) in {"N31_00_E076_00": (31, 76), "N31_00_E077_00": (31, 77), "N30_00_E077_00": (30, 77)}.items():
    tiles.append(HT.load_tile(C.RAW / f"Copernicus_DSM_COG_10_{t}_DEM.tif", (lon0 - 0.0001, lat0 + 0.0001, lon0 + 0.9999, lat0 + 1.0), t.replace("_00", "")))
tr = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True); utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
# water pixels in the four-tile region (+ 0.2 degree margin)
with rasterio.open(C.RAW / "hp_gsw.tif") as s:
    w = from_bounds(75.8, 29.8, 78.2, 33.2, s.transform).round_offsets().round_lengths(); a = s.read(1, window=w, boundless=True, fill_value=255); tw = s.window_transform(w)
rr, cc = np.where((a >= 50) & (a <= 100)); wx, wy = tw * (cc + 0.5, rr + 0.5); WT = cKDTree(np.c_[utm.transform(wx, wy)[0], utm.transform(wx, wy)[1]]); print("water pixels", len(rr), flush=True); del a
gl = gpd.read_file(C.RAW / "hp_glim.geojson").to_crs("EPSG:4326"); cls = gl["xx"].astype(str).str[:2]
gm = gl.to_crs(32643).geometry.area.groupby(cls).sum(); KEEP = [k for k, v in (gm / gm.sum()).items() if v >= 0.01]; print("GLiM classes", KEEP, flush=True)
gl["cls"] = cls; gl = gl[gl.cls.isin(KEEP)][["cls", "geometry"]]
rows = []
for seed in range(seeds):
    parts = [HT.draw(T, seed) for T in tiles]; X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); xy = np.vstack([p[2] for p in parts])
    lon, lat = tr.transform(xy[:, 0], xy[:, 1]); pts = gpd.GeoDataFrame(geometry=[Point(a_, b_) for a_, b_ in zip(lon, lat)], crs="EPSG:4326")
    dist = gpd.sjoin(pts, D, how="left", predicate="within").groupby(level=0).district.first().reindex(range(len(pts))).to_numpy()
    ux, uy = utm.transform(lon, lat); water = np.log1p(WT.query(np.c_[ux, uy])[0]); inwr = (lat >= 30.3) & (lat <= 33.2)
    gj = gpd.sjoin(pts, gl, how="left", predicate="within"); gj = gj[~gj.index.duplicated()].reindex(range(len(pts))).cls.to_numpy(); G = np.stack([(gj == k).astype(float) for k in KEEP], 1)
    keep = inwr & (dist != None); X, y, dist, water, G = X[keep], y[keep], dist[keep], water[keep], G[keep]; print(f"seed {seed}: {len(y)} points kept of {len(keep)}", flush=True)
    V = {"14 terrain": X, "+ water": np.c_[X, water], "+ geology": np.c_[X, G], "+ water + geology": np.c_[X, water, G]}
    for d in sorted(D.district):
        te = dist == d
        if te.sum() < 40 or len(set(y[te])) < 2 or (y[te] == 1).sum() < 20: continue
        for vn, XX in V.items():
            auc = roc_auc_score(y[te], HT.MODELS["RF"](seed).fit(XX[~te], y[~te]).predict(XX[te]))
            rows.append(dict(district=d, variant=vn, seed=seed, heldout_auc=auc, n_test=int(te.sum()), n_pos=int((y[te] == 1).sum())))
    print(f"[{time.time()-t0:5.0f}s] seed {seed} done", flush=True)
R = pd.DataFrame(rows); R.to_csv("a10/results/district_wg_seeds.csv", index=False)
S = R.pivot_table(index="district", columns="variant", values="heldout_auc", aggfunc="mean"); S["n_pos"] = R.groupby("district").n_pos.first()
for v in ["+ water", "+ geology", "+ water + geology"]: S["gain " + v] = S[v] - S["14 terrain"]
S.round(3).to_csv("a10/results/district_wg_summary.csv"); print(S.round(3).to_string())
P = R.pivot_table(index=["district", "seed"], columns="variant", values="heldout_auc")
print("\nmean held-out AUC over districts:\n", R.groupby(["variant", "seed"]).heldout_auc.mean().groupby("variant").agg(["mean", "std"]).round(3))
for v in ["+ water", "+ geology", "+ water + geology"]:
    d = (P[v] - P["14 terrain"]).groupby("district").mean(); print(f"{v}: mean gain {d.mean():+.3f}, improved in {(d > 0).sum()} of {len(d)} districts, worst {d.min():+.3f}, best {d.max():+.3f}")
