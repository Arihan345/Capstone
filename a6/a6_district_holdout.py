"""A6: district-level hold-out for the hazard model. Landslides from the home tile and the three A5 tiles are pooled and each Himachal district in turn is held out whole:
train on every other district's points, score the held-out district. This is a much coarser spatial split than the 3 km blocks.
Models: Random Forest (14 terrain features), Random Forest without elevation (13), frequency ratio. Same negative protocol as A5 (5 draws).
Reference for each district: the 3 km spatial-block CV AUC computed on the same pooled points restricted to that district.
Needs data/raw/osm_districts_hp.json (fetch_osm_env.py) and the five tiles from a5_fetch.py.   Usage: python a6/a6_district_holdout.py [seeds=5]"""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a5"))
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, polygonize, unary_union
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from src import config as C
import a5_hazard_transfer as HT
t0 = time.time()
def districts():
    els = json.load(open(C.RAW / "osm_districts_hp.json"))["elements"]; recs = []
    for e in els:
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in e.get("members", []) if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry") and len(m["geometry"]) > 1]
        polys = list(polygonize(unary_union(linemerge(lines)))) if lines else []
        if polys: recs.append(dict(district=e["tags"]["name"], geometry=unary_union(polys)))
    return gpd.GeoDataFrame(recs, crs="EPSG:4326")
if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5; D = districts(); print("districts with outlines:", len(D), sorted(D.district), flush=True)
    tiles = [HT.load_tile(C.RAW / "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif", (75.9999, 32.0001, 76.9999, 33.0), "N32E076")]
    for t, (lat0, lon0) in {"N31_00_E076_00": (31, 76), "N31_00_E077_00": (31, 77), "N30_00_E077_00": (30, 77)}.items():
        tiles.append(HT.load_tile(C.RAW / f"Copernicus_DSM_COG_10_{t}_DEM.tif", (lon0 - 0.0001, lat0 + 0.0001, lon0 + 0.9999, lat0 + 1.0), t.replace("_00", "")))
    el = tiles[0]["names"].index("elevation"); tr = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True); rows = []
    for seed in range(seeds):
        parts = [HT.draw(T, seed) for T in tiles]; X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); xy = np.vstack([p[2] for p in parts])
        lon, lat = tr.transform(xy[:, 0], xy[:, 1]); pts = gpd.GeoDataFrame(geometry=[Point(a, b) for a, b in zip(lon, lat)], crs="EPSG:4326")
        dist = gpd.sjoin(pts, D, how="left", predicate="within").groupby(level=0).district.first().reindex(range(len(pts))).to_numpy()
        g = (xy[:, 0] // 3000).astype(int) * 100000 + (xy[:, 1] // 3000).astype(int)
        for d in sorted(D.district):
            te = dist == d
            if te.sum() < 40 or len(set(y[te])) < 2 or (y[te] == 1).sum() < 20: continue
            tr_ = ~te & (dist != None)                                                   # train on points that lie in any other district
            for variant, cols in (("14 features", list(range(X.shape[1]))), ("13 features, no elevation", [j for j in range(X.shape[1]) if j != el])):
                for mn, mk in HT.MODELS.items():
                    if mn == "FR" and variant != "14 features": continue
                    auc = roc_auc_score(y[te], mk(seed).fit(X[tr_][:, cols], y[tr_]).predict(X[te][:, cols]))
                    inr = [roc_auc_score(y[te][b], mk(seed).fit(X[te][a][:, cols], y[te][a]).predict(X[te][b][:, cols])) for a, b in GroupKFold(5).split(X[te], y[te], g[te]) if len(set(y[te][b])) == 2]
                    rows.append(dict(district=d, variant=variant, model=mn, seed=seed, heldout_auc=auc, block_cv_auc_inside=float(np.mean(inr)) if inr else np.nan, n_test=int(te.sum()), n_pos=int((y[te] == 1).sum())))
        print(f"[{time.time()-t0:5.0f}s] seed {seed} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv("a6/results/district_holdout_seeds.csv", index=False)
    S = R.groupby(["district", "variant", "model"]).agg(n_test=("n_test", "first"), n_pos=("n_pos", "first"), heldout_auc=("heldout_auc", "mean"), seed_sd=("heldout_auc", "std"), block_cv_inside=("block_cv_auc_inside", "mean")).round(3).reset_index()
    S.to_csv("a6/results/district_holdout_summary.csv", index=False); print(S.to_string())
    print("\npooled mean held-out AUC by model/variant:\n", R.groupby(["variant", "model"]).heldout_auc.agg(["mean", "std"]).round(3))
