"""A6: multi-objective alignment search (NSGA-II) in place of weight presets.
Decision variables: the weights of the cost layers the router uses (terrain, hazard, ridge/valley, stream, learned A1 behaviour, protected areas, tree cover, population attraction, length).
Each candidate is routed with the numba router and scored on FOUR objectives (all minimised):
  f1 cost       build + maintenance + user cost (A2, PLACEHOLDER relative units)
  f2 risk       expected landslide repair + closure cost (A2, placeholder rates; hazard = held-out per-quadrant map)
  f3 env        km inside protected areas + 0.25 x km through tree cover   (the 0.25 is a project choice, not a standard)
  f4 access     minus the population within 1 km of the route (WorldPop 2020); more people served = lower
Outputs per origin-destination pair: the non-dominated set, the five preset methods scored the same way, and how many presets the NSGA-II set dominates.
Usage: PYTHONPATH=. python a6/a6_moo.py [pairs=6] [pop=32] [gens=15] [--smoke]"""
import sys, json, time, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "."]
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a2_lifecycle as L
from src import fastroute as fr, config as C
import rasterio, rasterio.features
from rasterio.warp import reproject, Resampling
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize, unary_union
import geopandas as gpd
from scipy import ndimage as ndi
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
smoke = "--smoke" in sys.argv; args = [a for a in sys.argv[1:] if not a.startswith("--")]
NP, POP, GEN = (int(args[0]) if len(args) > 0 else 6), (int(args[1]) if len(args) > 1 else 32), (int(args[2]) if len(args) > 2 else 15)
if smoke: NP, POP, GEN = 1, 12, 3
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); Ly.lsm = folds["lsm_q0"]; H0, W0 = Ly.raw.shape; net = RN.RoadNet("data/raw/osm_roads_tile.json"); tf = Ly.transform

def protected_raster():
    els = json.load(open("data/raw/osm_protected_hp.json"))["elements"]; polys = []
    for e in els:
        if e["type"] == "way" and e.get("geometry") and len(e["geometry"]) > 3:
            pts = [(p["lon"], p["lat"]) for p in e["geometry"]]
            if pts[0] == pts[-1]: polys.append(Polygon(pts))
        elif e["type"] == "relation":
            ls = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in e.get("members", []) if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry") and len(m["geometry"]) > 1]
            if ls: polys += list(polygonize(unary_union(linemerge(ls))))
    g = gpd.GeoSeries([p.buffer(0) for p in polys], crs="EPSG:4326").to_crs(C.CRS)
    return rasterio.features.rasterize(((geom, 1) for geom in g if not geom.is_empty), out_shape=(H0, W0), transform=tf, fill=0, dtype="uint8").astype(bool)
PROT = protected_raster(); log("protected cells in the tile:", int(PROT.sum()), f"({100 * PROT.mean():.1f}%)")
pop = np.zeros((H0, W0), "float32")
with rasterio.open("data/raw/hp_pop_100m.tif") as s: reproject(rasterio.band(s, 1), pop, src_transform=s.transform, src_crs=s.crs, src_nodata=-99999.0, dst_transform=tf, dst_crs=C.CRS, resampling=Resampling.average, dst_nodata=0)
POP30 = np.nan_to_num(pop) * (900.0 / 7270.0); log("population in the tile (approx):", int(POP30.sum()))      # WorldPop 3 arc-second cell is about 7,270 m2 at 32 N
TREE = (Ly.lc == 10); popn = np.clip(np.log1p(ndi.uniform_filter(POP30, 11) * 121) / 8.0, 0, 1)                 # smoothed population attraction, 0..1
SAFE_LC = [k for k in S.LC_CODES if k not in (50, 60)]; Mrsf = S.fit_rsf(Ly, net.way_points([1, 2, 3]), SAFE_LC, False, seed=0); rsf = S.rsf_cell(Ly, Mrsf); rsf_n = (rsf / np.median(rsf)).astype("float32")
p_haz = Ly.lsm; RATES = L.RATES; LP = L.lifecycle_router_params(RATES); BASE = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1)
NAMES = ["w_slope", "w_lsm", "w_ridge", "w_valley", "w_stream", "w_relief", "w_rsf", "w_prot", "w_tree", "w_pop", "w_len", "grade_scale"]
def cell_from(x):
    w = dict(zip(NAMES, x)); c = (w["w_slope"] * Ly.constr + w["w_lsm"] * p_haz + w["w_ridge"] * Ly.ridge + w["w_valley"] * Ly.valley + w["w_stream"] * Ly.near_stream + w["w_relief"] * Ly.relief
         + w["w_rsf"] * rsf_n + w["w_prot"] * PROT + w["w_tree"] * TREE + w["w_pop"] * (1 - popn) + w["w_len"] + 1e-3)
    return c.astype("float32"), {**BASE, "grade_w": BASE["grade_w"] * w["grade_scale"], "hard_w": BASE["hard_w"] * w["grade_scale"]}
LO = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.05, 0.3]); HI = np.array([2, 2, 1, 1, 1, 1, 2, 4, 1, 1, 1.5, 3])
def score(path_rc):
    xy = np.array([tf * (c + .5, r + .5) for r, c in path_rc]); m = L.path_metrics(Ly, xy, p_haz); lc = L.lifecycle(m, RATES)
    pts = L.resample(xy); c_ = np.clip(((pts[:, 0] - tf.c) / 30).astype(int), 0, W0 - 1); r_ = np.clip(((tf.f - pts[:, 1]) / 30).astype(int), 0, H0 - 1); st = np.maximum(np.hypot(*np.diff(pts, axis=0).T), 1e-6) / 1000
    prot_km = float(st[PROT[r_[1:], c_[1:]]].sum()); tree_km = float(st[TREE[r_[1:], c_[1:]]].sum())
    r0, r1, c0, c1 = max(r_.min() - 40, 0), min(r_.max() + 41, H0), max(c_.min() - 40, 0), min(c_.max() + 41, W0); mk = np.zeros((r1 - r0, c1 - c0), bool); mk[r_ - r0, c_ - c0] = True
    served = float(POP30[r0:r1, c0:c1][ndi.binary_dilation(mk, iterations=33)].sum())
    return np.array([lc["build"] + lc["maint"] + lc["user"], lc["repair"] + lc["closure"], prot_km + 0.25 * tree_km, -served]), dict(length_km=m["length_km"], prot_km=prot_km, tree_km=tree_km, served=served, **{k: lc[k] for k in ("build", "maint", "user", "repair", "closure")})
def evaluate(x, s, t):
    cell, P = cell_from(x); path = R.route(Ly, cell, s, t, P, margin=60)
    return (None, None) if path is None else score(path)
def dominates(a, b): return bool((a <= b).all() and (a < b).any())
def nd_sort(F):
    n = len(F); dom = [[j for j in range(n) if dominates(F[i], F[j])] for i in range(n)]; cnt = np.array([sum(dominates(F[j], F[i]) for j in range(n)) for i in range(n)]); fronts = [[i for i in range(n) if cnt[i] == 0]]
    while fronts[-1]:
        nxt = []
        for i in fronts[-1]:
            for j in dom[i]:
                cnt[j] -= 1
                if cnt[j] == 0: nxt.append(j)
        fronts.append(nxt)
    return fronts[:-1]
def crowd(F):
    n, m = F.shape; d = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k]); d[o[0]] = d[o[-1]] = np.inf; rng = F[o[-1], k] - F[o[0], k] + 1e-12
        for a in range(1, n - 1): d[o[a]] += (F[o[a + 1], k] - F[o[a - 1], k]) / rng
    return d
def nsga2(s, t, rng, presets):
    X = [LO + (HI - LO) * rng.random(len(LO)) for _ in range(POP - len(presets))] + presets; ev = [evaluate(x, s, t) for x in X]; keep = [i for i, e in enumerate(ev) if e[0] is not None]
    X, ev = [X[i] for i in keep], [ev[i] for i in keep]
    for g in range(GEN):
        F = np.array([e[0] for e in ev]); fr_ = nd_sort(F); rank = np.zeros(len(F), int); cd = np.zeros(len(F))
        for k, f in enumerate(fr_): rank[f] = k; cd[f] = crowd(F[f])
        def pick():
            a, b = rng.integers(len(X), size=2); return a if (rank[a], -cd[a]) < (rank[b], -cd[b]) else b
        kids = []
        while len(kids) < POP:
            p1, p2 = X[pick()], X[pick()]; u = rng.random(len(LO)); beta = np.where(u <= .5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16)); c = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
            mut = rng.random(len(LO)) < 1.5 / len(LO); c = np.where(mut, c + rng.normal(0, 0.15, len(LO)) * (HI - LO), c); kids.append(np.clip(c, LO, HI))
        kev = [evaluate(x, s, t) for x in kids]; ok = [i for i, e in enumerate(kev) if e[0] is not None]; X += [kids[i] for i in ok]; ev += [kev[i] for i in ok]
        F = np.array([e[0] for e in ev]); fr_ = nd_sort(F); sel = []
        for f in fr_:
            if len(sel) + len(f) <= POP: sel += f
            else: sel += [f[i] for i in np.argsort(-crowd(F[f]))[:POP - len(sel)]]; break
        X, ev = [X[i] for i in sel], [ev[i] for i in sel]
    F = np.array([e[0] for e in ev]); front = nd_sort(F)[0]; return [X[i] for i in front], [ev[i] for i in front]
def preset(**kw):
    x = np.zeros(len(NAMES)); x[NAMES.index("grade_scale")] = 1.0; x[NAMES.index("w_len")] = 0.2
    for k, v in kw.items(): x[NAMES.index(k)] = v
    return x
PRESETS = {"Shortest": preset(w_len=1.0, grade_scale=0.3), "Hand-set": preset(w_slope=0.5, w_lsm=0.5), "Learned (A1)": preset(w_rsf=1.0, w_len=0.0), "Risk-averse": preset(w_slope=0.5, w_lsm=2.0), "Environment-first": preset(w_slope=0.5, w_prot=4.0, w_tree=1.0), "Access-first": preset(w_slope=0.5, w_pop=1.0)}
if __name__ == "__main__":
    study = (76.15, 32.05, 76.45, 32.35); trips = net.trips(NP + 4, min_km=6, max_km=14, seed=11, quad=0, bbox=study)[:NP]; log(len(trips), "origin-destination pairs from real roads inside the study area")
    rows, fronts = [], []; rng = np.random.default_rng(0)
    for k, tr in enumerate(trips):
        r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
        real = score([(int((tf.f - y) / 30), int((x - tf.c) / 30)) for x, y in tr["xy"]]); pres = {n: evaluate(x, s, t) for n, x in PRESETS.items()}
        Xf, Ef = nsga2(s, t, rng, list(PRESETS.values())); F = np.array([e[0] for e in Ef]); pf = {n: v[0] for n, v in pres.items() if v[0] is not None}
        dom = {n: int(sum(dominates(f, v) for f in F)) > 0 for n, v in pf.items()}; log(f"pair {k}: {tr['km']:.1f} km real road; front size {len(F)}; presets dominated by the NSGA-II set: {sum(dom.values())}/{len(dom)}")
        rows.append(dict(pair=k, real_km=tr["km"], front_size=len(F), presets_scored=len(pf), presets_dominated=sum(dom.values()), real_road_dominated=bool(any(dominates(f, real[0]) for f in F)),
                         **{f"dominated_{n}": d for n, d in dom.items()}, f1_range=float(np.ptp(F[:, 0]) / np.mean(F[:, 0])), f2_range=float(np.ptp(F[:, 1]) / np.mean(F[:, 1])), f3_range=float(np.ptp(F[:, 2])), f4_range=float(np.ptp(F[:, 3]))))
        for x, (f, info) in zip(Xf, Ef): fronts.append(dict(pair=k, kind="front", **dict(zip(["cost", "risk", "env", "neg_pop_served"], f)), **info, **dict(zip(NAMES, x.round(3)))))
        for n, v in pres.items():
            if v[0] is not None: fronts.append(dict(pair=k, kind="preset:" + n, **dict(zip(["cost", "risk", "env", "neg_pop_served"], v[0])), **v[1]))
        fronts.append(dict(pair=k, kind="real road", **dict(zip(["cost", "risk", "env", "neg_pop_served"], real[0])), **real[1]))
    tag = "_smoke" if smoke else ""; pd.DataFrame(fronts).to_csv(f"a6/results/moo_solutions{tag}.csv", index=False); S_ = pd.DataFrame(rows); S_.to_csv(f"a6/results/moo_summary{tag}.csv", index=False); print(S_.round(3).to_string())
