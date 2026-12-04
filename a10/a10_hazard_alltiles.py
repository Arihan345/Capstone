"""A10 (whole-HP step 2): union hazard model on all seven tiles with leave-one-tile-out (LOTO) testing, and the hazard rasters used for routing on the three new tiles.
Tiles: N32E076 (home), N31E076, N31E077, N30E077, N32E077, N31E078, N32E078. Sites per tile: INV, GSI probable sites, Bhuvan 2023 (one point per polygon, one per 30 m cell).
Negatives per tile: random cells within 10 km of a site and >= 200 m from one, as many as sites; edge-fill cells (0 m) and a 17-cell rim excluded.
For each held-out tile: M0 (inventory only) and M2 (inventory + GSI + Bhuvan) trained on the other six tiles, scored on the held-out tile's INV, GSI and B23 sites against its negatives. NSEED draws, 150 trees.
Then the M2 model trained WITHOUT the new tile is applied to each new tile (14 features, cell by cell) and saved as models/lsm_union_loto_<tile>.npz (the planning hazard for that tile; no label from the tile is used).
Output: a10/results/hazard_alltiles_loto.csv, hazard_alltiles_loto_summary.csv. Usage: PYTHONPATH=. python a10/a10_hazard_alltiles.py"""
import os, time, gc, numpy as np, pandas as pd, geopandas as gpd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); NSEED = int(os.environ.get("NSEED", "2")); NT = 150
GSI = gpd.read_file("data/raw/gsi_hp/gsi_probable_sites.gpkg"); B23 = gpd.read_file("data/raw/bhuvan/disaster_LS_HIMACHALPRADESH_2023.geojson")
INVALL = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry").to_crs(C.CRS)
TILES = {"N32E076": (76, 32), "N31E076": (76, 31), "N31E077": (77, 31), "N30E077": (77, 30), "N32E077": (77, 32), "N31E078": (78, 31), "N32E078": (78, 32)}; NEW = ["N32E077", "N31E078", "N32E078"]
def build(lo, la):
    grid.BBOX_WGS84 = (lo - 0.0001, la + 0.0001, lo + 0.9999, la + 1.0) if (lo, la) != (76, 32) else (75.9999, 32.0001, 76.9999, 33.0)
    dem, tf, stack, names = features.build_stack_buffered(C.RAW / f"Copernicus_DSM_COG_10_N{la}_00_E{lo:03d}_00_DEM.tif"); return dem, tf, stack, names
def samples(name, lo, la):
    dem, tf, stack, names = build(lo, la); H, W = dem.shape; dem = np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"); ext = (tf.c, tf.f + tf.e * H, tf.c + tf.a * W, tf.f)
    def pts(g, poly):
        g = g.to_crs(C.CRS); g = gpd.GeoDataFrame(geometry=g.geometry.representative_point() if poly else g.geometry, crs=C.CRS); return g.cx[ext[0]:ext[2], ext[1]:ext[3]].reset_index(drop=True)
    S = {"INV": pts(INVALL, False), "GSI": pts(GSI, True), "B23": pts(B23, True)}
    for k in S:
        r, c = rowcol(tf, S[k].geometry.x.values, S[k].geometry.y.values); S[k] = S[k].assign(_k=np.asarray(r) * 100000 + np.asarray(c)).drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    allpos = pd.concat([gpd.GeoDataFrame(v.assign(src=k), crs=C.CRS) for k, v in S.items()], ignore_index=True)
    P = np.c_[allpos.geometry.x, allpos.geometry.y]; pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
    domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem) & ~ndi.binary_dilation(dem <= 0, iterations=17); out = []
    for seed in range(NSEED):
        neg = inventory.sample_negatives(allpos[["geometry"]], dem.shape, tf, n=len(allpos), seed=seed, valid=domain); neg = gpd.GeoDataFrame(geometry=neg.geometry, crs=C.CRS).assign(src="NEG")
        pool = pd.concat([allpos, neg], ignore_index=True); X = inventory.sample_stack(stack, tf, pool); ok = np.isfinite(X).all(1); out.append((X[ok].astype("float32"), pool.src.values[ok]))
    log(name, {k: len(v) for k, v in S.items()}); del stack, dem; gc.collect(); return out
D = {n: samples(n, *v) for n, v in TILES.items()}; rows = []; models = {}
for held in TILES:
    for seed in range(NSEED):
        Xtr = np.vstack([D[t][seed][0] for t in TILES if t != held]); str_ = np.concatenate([D[t][seed][1] for t in TILES if t != held]); ytr = (str_ != "NEG").astype(int)
        Xte, ste = D[held][seed]; yte = (ste != "NEG").astype(int)
        for mn, srcs in (("M0 INV", ["INV"]), ("M2 INV+GSI+B23", ["INV", "GSI", "B23"])):
            a = np.isin(str_, srcs + ["NEG"]); rf = RandomForestClassifier(NT, n_jobs=-1, class_weight="balanced", random_state=seed, min_samples_leaf=2).fit(Xtr[a], ytr[a]); p = rf.predict_proba(Xte)[:, 1]
            for t in ["INV", "GSI", "B23"]:
                k = np.isin(ste, [t, "NEG"])
                if (yte[k] == 1).sum() >= 5: rows.append(dict(held_out=held, seed=seed, model=mn, test=t, auc=roc_auc_score(yte[k], p[k]), n_pos=int((ste == t).sum())))
            if held in NEW and seed == 0 and mn.startswith("M2"): models[held] = rf
        log("LOTO", held, "seed", seed, "done")
df = pd.DataFrame(rows); df.to_csv("a10/results/hazard_alltiles_loto.csv", index=False)
s = df.groupby(["held_out", "model", "test"]).agg(auc=("auc", "mean"), sd=("auc", "std"), n_pos=("n_pos", "first")).round(3).reset_index(); s.to_csv("a10/results/hazard_alltiles_loto_summary.csv", index=False)
pd.set_option("display.width", 200); print(s.pivot_table(index=["held_out", "test"], columns="model", values="auc").to_string()); del D; gc.collect()
for t in NEW:   # planning hazard raster of each new tile from the model that never saw it
    lo, la = TILES[t]; dem, tf, stack, names = build(lo, la); n, H, W = stack.shape; lsm = np.zeros((H, W), "float32"); rf = models[t]
    for r0 in range(0, H, 100): lsm[r0:r0 + 100] = rf.predict_proba(np.nan_to_num(stack[:, r0:r0 + 100, :].reshape(n, -1).T))[:, 1].reshape(-1, W)
    np.savez_compressed(f"models/lsm_union_loto_{t}.npz", lsm=lsm, x0=tf.c, y0=tf.f); log("hazard raster", t, "mean", float(lsm.mean()), "p95", float(np.percentile(lsm, 95))); del stack, dem; gc.collect()
log("done")
