"""A10 (whole-HP step): does the hazard model trained on the home tile (N32E076) transfer to the three new tiles, and does the union catalogue help there?
Targets: N32E077 (Lahaul, upper Kullu, east Chamba), N31E078 (Kinnaur, east Shimla), N32E078 (Spiti, upper Kinnaur). No target label is seen in transfer.
Models trained on the home tile only: M0 = inventory; M2 = inventory + GSI probable sites + Bhuvan 2023 polygons. Sites = one point per polygon, deduplicated per 30 m cell.
Each is scored on the target tile's INV, GSI and B23 sites against random target cells (within 10 km of any site, >= 200 m from one), 5 seeds, 300 trees. Variants: 14 features, and 13 features without elevation
(Spiti and Lahaul sit 1,000 to 3,000 m higher than the home tile). Ceiling = 3 km spatial-block CV inside the target tile with the same sites (what a model trained there would reach).
Edge-fill cells (0 m, the corners of the rotated UTM grid) and a 17-cell rim are excluded from the negative pool; the first run without this mask is kept as hazard_newtiles_summary_nofillmask.csv.
Output: a10/results/hazard_newtiles.csv, hazard_newtiles_summary.csv. Usage: PYTHONPATH=. python a10/a10_hazard_newtiles.py"""
import os, time, gc, numpy as np, pandas as pd, geopandas as gpd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); NSEED = int(os.environ.get("NSEED", "5")); BLK = 3000
GSI = gpd.read_file("data/raw/gsi_hp/gsi_probable_sites.gpkg"); B23 = gpd.read_file("data/raw/bhuvan/disaster_LS_HIMACHALPRADESH_2023.geojson")
INVALL = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry").to_crs(C.CRS)
def samples(lo, la, name, dem_file):
    grid.BBOX_WGS84 = (lo - 0.0001, la + 0.0001, lo + 0.9999, la + 1.0)
    dem, tf, stack, names = features.build_stack_buffered(C.RAW / dem_file); H, W = dem.shape; dem = np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32")
    ext = (tf.c, tf.f + tf.e * H, tf.c + tf.a * W, tf.f)
    def pts(g, poly):
        g = g.to_crs(C.CRS); g = gpd.GeoDataFrame(geometry=g.geometry.representative_point() if poly else g.geometry, crs=C.CRS); return g.cx[ext[0]:ext[2], ext[1]:ext[3]].reset_index(drop=True)
    S = {"INV": pts(INVALL, False), "GSI": pts(GSI, True), "B23": pts(B23, True)}
    for k in S:
        r, c = rowcol(tf, S[k].geometry.x.values, S[k].geometry.y.values); S[k] = S[k].assign(_k=np.asarray(r) * 100000 + np.asarray(c)).drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    log(name, "stack", stack.shape, "sites", {k: len(v) for k, v in S.items()}, "elev p1-p99", np.nanpercentile(dem, [1, 99]).round(0))
    allpos = pd.concat([gpd.GeoDataFrame(v.assign(src=k), crs=C.CRS) for k, v in S.items()], ignore_index=True)
    P = np.c_[allpos.geometry.x, allpos.geometry.y]; pr, pc = rowcol(tf, P[:, 0], P[:, 1]); m = np.zeros(dem.shape, bool); m[np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)] = True
    fillbad = ndi.binary_dilation(dem <= 0, iterations=17)   # rotated-grid corners come back as 0 m: keep them (and a 17-cell rim) out of the negative pool
    domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem) & ~fillbad; out = []
    for seed in range(NSEED):
        neg = inventory.sample_negatives(allpos[["geometry"]], dem.shape, tf, n=len(allpos), seed=seed, valid=domain); neg = gpd.GeoDataFrame(geometry=neg.geometry, crs=C.CRS).assign(src="NEG")
        pool = pd.concat([allpos, neg], ignore_index=True); xy = np.c_[pool.geometry.x, pool.geometry.y]; X = inventory.sample_stack(stack, tf, pool); ok = np.isfinite(X).all(1)
        out.append((X[ok].astype("float32"), pool.src.values[ok], xy[ok]))
    del stack, dem, m, domain; gc.collect(); return out, names, {k: len(v) for k, v in S.items()}
home, names, hn = samples(76, 32, "home N32E076", "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif"); el = names.index("elevation"); rows = []
TG = {"N32E077": (77, 32), "N31E078": (78, 31), "N32E078": (78, 32)}
for tn, (lo, la) in TG.items():
    tgt, _, tnn = samples(lo, la, tn, f"Copernicus_DSM_COG_10_N{la}_00_E{lo:03d}_00_DEM.tif")
    for seed in range(NSEED):
        Xh, sh, _ = home[seed]; Xt, st, xyt = tgt[seed]; yh = (sh != "NEG").astype(int); yt = (st != "NEG").astype(int); gt = (xyt[:, 0] // BLK).astype(int) * 100000 + (xyt[:, 1] // BLK).astype(int)
        for var, cols in (("14 features", list(range(Xh.shape[1]))), ("13 features, no elevation", [j for j in range(Xh.shape[1]) if j != el])):
            for mn, srcs in (("M0 INV", ["INV"]), ("M2 INV+GSI+B23", ["INV", "GSI", "B23"])):
                a = np.isin(sh, srcs + ["NEG"]); rf = RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xh[a][:, cols], yh[a]); p = rf.predict_proba(Xt[:, cols])[:, 1]
                for t in ["INV", "GSI", "B23"]:
                    k = np.isin(st, [t, "NEG"])
                    if (yt[k] == 1).sum() >= 5: rows.append(dict(target=tn, seed=seed, variant=var, kind="transfer", model=mn, test=t, auc=roc_auc_score(yt[k], p[k]), n_pos=int((st == t).sum())))
            # ceiling: block CV inside the target tile, trained on all target sources
            res = {t: [] for t in ["INV", "GSI", "B23"]}
            for tr, te in GroupKFold(5).split(Xt, yt, gt):
                rf = RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xt[tr][:, cols], yt[tr])
                for t in res:
                    k = te[np.isin(st[te], [t, "NEG"])]
                    if (yt[k] == 1).sum() >= 5 and (yt[k] == 0).sum() >= 5: res[t].append(roc_auc_score(yt[k], rf.predict_proba(Xt[k][:, cols])[:, 1]))
            for t, v in res.items():
                if v: rows.append(dict(target=tn, seed=seed, variant=var, kind="in-tile CV (ceiling)", model="union, trained in tile", test=t, auc=float(np.mean(v)), n_pos=int((st == t).sum())))
        log(tn, "seed", seed, "done")
    del tgt; gc.collect()
df = pd.DataFrame(rows); os.makedirs("a10/results", exist_ok=True); df.to_csv("a10/results/hazard_newtiles.csv", index=False)
s = df.groupby(["target", "variant", "kind", "model", "test"]).agg(auc=("auc", "mean"), sd=("auc", "std"), n_pos=("n_pos", "first"), seeds=("auc", "size")).round(3).reset_index(); s.to_csv("a10/results/hazard_newtiles_summary.csv", index=False)
pd.set_option("display.width", 220); print(s.to_string(index=False))
