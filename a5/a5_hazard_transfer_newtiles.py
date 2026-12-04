"""A5 (hazard part): does the 14-feature terrain model learned in one region predict landslides in a region it never saw?
Source = the home tile (N32 E076, 76-77 E, 32-33 N, 718 distinct landslide coordinates). Targets = other Copernicus tiles with recorded landslides from the same inventory.
Protocol is identical to train_hazard_tile.py: negatives are random cells within 10 km of a recorded landslide and >= 200 m from one, as many as positives, 5 draws.
Reported per target tile and per model (Random Forest, frequency ratio):
  transfer AUC   train on the source tile only, score the target tile (no target label is ever seen)
  in-region AUC  3 km spatial-block CV inside the target tile (what a model trained there would get; the ceiling)
  reverse AUC    train on the target tile, score the source tile
  all variants also without elevation (13 features), because absolute elevation differs between regions and is the top feature.
Usage:  python a5/a5_hazard_transfer.py                       real tiles (run a5_fetch.py first)
        python a5/a5_hazard_transfer.py --self-test           splits the home tile north/south to check the code path"""
import sys, json, time, argparse, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from rasterio.transform import rowcol
from src import config as C, grid, features, inventory
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

class FR:
    def __init__(s, bins=10): s.bins = bins
    def fit(s, X, y):
        s.edges, s.tab = [], []
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, s.bins + 1)[1:-1])); b = np.digitize(X[:, j], e); k = len(e) + 1
            pos = np.bincount(b[y == 1], minlength=k) / max((y == 1).sum(), 1); allc = np.bincount(b, minlength=k) / len(y)
            s.edges.append(e); s.tab.append(np.where(allc > 0, pos / np.maximum(allc, 1e-9), 0.0))
        return s
    def predict(s, X): return sum(s.tab[j][np.digitize(X[:, j], s.edges[j])] for j in range(X.shape[1]))
class RF:
    def __init__(s, seed): s.seed = seed
    def fit(s, X, y): s.m = RandomForestClassifier(300, n_jobs=2, class_weight="balanced", random_state=s.seed).fit(X, y); return s
    def predict(s, X): return s.m.predict_proba(X)[:, 1]
MODELS = {"RF": lambda seed: RF(seed), "FR": lambda seed: FR(10)}

def load_tile(dem_path, bbox, label):
    grid.BBOX_WGS84 = bbox; mg = grid.MARGIN
    big, tr2 = grid.onto_grid_buffered(dem_path, mg)                  # buffered so flow-based features keep their upstream area at the tile edge
    fillb = ~np.isfinite(big) | (big == 0)                            # outside the source tile (rotated UTM grid corners and the buffer) comes back as NaN or 0 m
    if fillb.any():
        idx = ndi.distance_transform_edt(fillb, return_distances=False, return_indices=True); big = big[tuple(idx)]
    stack_b, names = features.build_stack(big, tr2)
    from rasterio.transform import from_origin
    sl = (slice(mg, -mg), slice(mg, -mg)); dem = big[sl].copy(); stack = np.ascontiguousarray(stack_b[(slice(None),) + sl], dtype='float32'); fill = fillb[sl].copy(); del stack_b, big, fillb; import gc, tempfile; fn = tempfile.mktemp(suffix='.npy', dir='/tmp'); np.save(fn, stack); del stack; gc.collect(); stack = np.load(fn, mmap_mode='r')
    tf = from_origin(tr2.c + mg * features.RES, tr2.f - mg * features.RES, features.RES, features.RES); H, W = dem.shape
    bad = ndi.binary_dilation(fill, iterations=17)
    pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat").drop_duplicates("geometry")
    pos = pos.cx[tf.c:tf.c + tf.a * W, tf.f + tf.e * H:tf.f].reset_index(drop=True)
    P = np.array([[q.x, q.y] for q in pos.geometry]); r, c = rowcol(tf, P[:, 0], P[:, 1]); r, c = np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)
    keep = ~bad[r, c]; pos, P, r, c = pos[keep].reset_index(drop=True), P[keep], r[keep], c[keep]
    m = np.zeros(dem.shape, bool); m[r, c] = True; domain = (ndi.distance_transform_edt(~m) * 30 <= 10000) & np.isfinite(dem) & ~bad
    log(f"{label}: grid {dem.shape}, {len(pos)} recorded landslides, {fill.mean() * 100:.1f}% edge fill masked, elevation p1-p99 {np.nanpercentile(dem, 1):.0f}-{np.nanpercentile(dem, 99):.0f} m")
    return dict(label=label, stack=stack, tf=tf, pos=pos, P=P, domain=domain, names=names, shape=dem.shape, dem=dem, bad=bad, elev=(float(np.nanpercentile(dem, 1)), float(np.nanpercentile(dem, 99))))

def draw(T, seed):
    if "cache" in T: return T["cache"][seed]
    neg = inventory.sample_negatives(T["pos"], T["shape"], T["tf"], n=len(T["pos"]), seed=seed, valid=T["domain"])
    X = np.vstack([inventory.sample_stack(T["stack"], T["tf"], T["pos"]), inventory.sample_stack(T["stack"], T["tf"], neg)]); y = np.r_[np.ones(len(T["pos"])), np.zeros(len(neg))]
    xy = np.vstack([T["P"], [(q.x, q.y) for q in neg.geometry]]); ok = np.isfinite(X).all(1); return X[ok], y[ok], xy[ok]

def freeze(T, seeds):   # keep only the sampled feature rows, drop the 700 MB raster stack
    T["cache"] = {sd: draw(T, sd) for sd in range(seeds)}; T["stack"] = None; T["dem"] = None; T["bad"] = None; T["domain"] = None; import gc; gc.collect(); return T

def run(S, Tg, seeds=5):
    rows = []; el = S["names"].index("elevation")
    for seed in range(seeds):
        Xs, ys, _ = draw(S, seed); Xt, yt, xyt = draw(Tg, seed); gt = (xyt[:, 0] // 3000).astype(int) * 100000 + (xyt[:, 1] // 3000).astype(int)
        for variant, cols in (("14 features", list(range(Xs.shape[1]))), ("13 features, no elevation", [j for j in range(Xs.shape[1]) if j != el])):
            for mn, mk in MODELS.items():
                m = mk(seed).fit(Xs[:, cols], ys); p = m.predict(Xt[:, cols]); tr_auc, tr_pr = roc_auc_score(yt, p), average_precision_score(yt, p)
                inr = [roc_auc_score(yt[te], mk(seed).fit(Xt[tr][:, cols], yt[tr]).predict(Xt[te][:, cols])) for tr, te in GroupKFold(5).split(Xt, yt, gt) if len(set(yt[te])) == 2]
                rev = roc_auc_score(ys, mk(seed).fit(Xt[:, cols], yt).predict(Xs[:, cols]))
                rows.append(dict(target=Tg["label"], variant=variant, model=mn, seed=seed, transfer_auc=tr_auc, transfer_pr_auc=tr_pr, in_region_auc=float(np.mean(inr)), reverse_auc=rev, n_target=int(len(yt))))
        log(f"{Tg['label']} seed {seed} done")
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    HOME = ("Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif", (75.9999, 32.0001, 76.9999, 33.0))
    if a.self_test:   # same code path, but "regions" are the south and north halves of the home tile
        d = C.RAW / HOME[0]; S = load_tile(d, (75.9999, 32.0001, 76.9999, 32.5), "self-test south"); targets = [load_tile(d, (75.9999, 32.5, 76.9999, 33.0), "self-test north")]; out = "a5/results/hazard_transfer_SELFTEST.csv"
    else:
        S = freeze(load_tile(C.RAW / HOME[0], HOME[1], "N32E076 (home)"), a.seeds); targets = []
        for t, (lat0, lon0) in {"N31_00_E078_00": (31, 78), "N32_00_E077_00": (32, 77), "N32_00_E078_00": (32, 78)}.items():
            p = C.RAW / f"Copernicus_DSM_COG_10_{t}_DEM.tif"
            if not p.exists(): print("missing", p, "- run python a5/a5_fetch.py"); continue
            targets.append((p, (lon0 - 0.0001, lat0 + 0.0001, lon0 + 0.9999, lat0 + 1.0), t.replace("_00", "")))
        out = "a5/results/hazard_transfer_newtiles.csv"
        if not targets: raise SystemExit("no target tiles found")
    rows = []
    import gc; meta_t = {}
    for spec in targets:                                   # load one target at a time: the 14-layer stack of a tile is ~700 MB
        Tg = freeze(load_tile(*spec), a.seeds) if isinstance(spec, tuple) else spec
        rows += run(S, Tg, a.seeds); meta_t[Tg["label"]] = dict(n_landslides=int(len(Tg["pos"])), elev_m=Tg["elev"]); del Tg; gc.collect()
        pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows); Path("a5/results").mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    s = df.groupby(["target", "variant", "model"])[["transfer_auc", "in_region_auc", "reverse_auc"]].agg(["mean", "std"]).round(3); print(s.to_string())
    json.dump({"source_elev_m": S["elev"], "targets": meta_t}, open(out.replace(".csv", "_meta.json"), "w"), indent=1)
