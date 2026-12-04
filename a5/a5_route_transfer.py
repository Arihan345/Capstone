"""A5 (route part): does the A1 road-preference model, learned on the home tile only, route real roads on tiles it never saw?
Source: OSM roads of the home tile (76-77 E, 32-33 N), headline A1 model = terrain + land cover without built-up and bare classes, no hazard term (same as a1_eval.py).
Targets: N31 E076, N31 E077, N30 E077 (DEM, WorldCover and OSM roads from a5_fetch.py). On each target tile:
  Shortest, Hand-set weights (hazard term = Random Forest trained on the home tile, applied to the target), Calibrated (10 Dharamshala roads),
  Learned, transferred (trained on home roads only: nothing from the target is used), Learned, in-region (trained on the other three quadrants of the target; the ceiling).
Test trips: real road stretches of 6 to 20 km inside one quadrant of the target tile; score = corridor F1 at 150 m; 5 seeds (trips and training samples both change).
Usage: python a5/a5_route_transfer.py [trips_per_quadrant=20] [seeds=5]       python a5/a5_route_transfer.py --smoke"""
import sys, os, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "a1"), str(ROOT / "a5"), str(ROOT / "a8")]
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a1_metrics as M
from src import fastroute as fr, config as C
from a1_tile_prep import landcover
import a5_hazard_transfer as HT
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
SMOKE = "--smoke" in sys.argv; args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 20; SEEDS = int(args[1]) if len(args) > 1 else 5
if SMOKE: N, SEEDS = 4, 1
TILES = {"N31_E076": (31, 76), "N31_E077": (31, 77), "N30_E077": (30, 77)}
if SMOKE: TILES = {"N31_E076": TILES["N31_E076"]}
TAG = os.environ.get("A5_TAG", "")                                         # A5_TAG=_newtiles A5_TILES=N32_E077,N31_E078,N32_E078 runs other tiles without overwriting the original results
if os.environ.get("A5_TILES"): TILES = {t: (int(t[1:3]), int(t[5:8])) for t in os.environ["A5_TILES"].split(",")}
OUT = Path("a5/results"); OUT.mkdir(parents=True, exist_ok=True); Path("models").mkdir(exist_ok=True)
NO_ROAD_LC = [k for k in S.LC_CODES if k not in (50, 60)]                 # built-up and bare contain the road surface itself (circularity guard)
hand = {**fr.DEFAULT}; cal = {**fr.DEFAULT, **json.load(open("models/route_params.json"))}
base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1)
Pm = lambda d: {**base, **{k: v for k, v in d.items() if k in base}}
zero = {"w_slope": 0, "w_lsm": 0, "w_ridge": 0, "w_valley": 0, "w_stream": 0, "w_relief": 0, "slope_w": 0}

def fast_way_points(net, step=30.0):
    """Same points as RoadNet.way_points, but computed once per way (the original rescans every node for every way; far too slow on dense networks)."""
    bounds = np.r_[0, np.flatnonzero(np.diff(net.wid)) + 1, len(net.wid)]; out = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]; xy = net.xy_all[a:b]; q = frozenset(np.unique(RN.quadrant(net.lonlat_all[a:b, 0], net.lonlat_all[a:b, 1])).tolist()); pts = []
        for u, v in zip(xy[:-1], xy[1:]):
            k = max(int(np.hypot(*(v - u)) // step), 1); pts.append(u + (v - u) * (np.arange(k)[:, None] / k))
        if pts: out.append((q, np.vstack(pts)))
    return out
def select(cache, quads):
    quads = set(quads); pts = [p for q, p in cache if q <= quads]; return np.vstack(pts) if pts else np.zeros((0, 2))

def convert_roads(name):
    dst = Path(f"models/a5_roads_{name}.json")
    if dst.exists(): return dst
    el = json.load(open(C.RAW / f"osm_roads_{TILEFILE[name]}.json"))["elements"]
    ways = [dict(id=e["id"], tags=e.get("tags", {}), coords=[[g["lon"], g["lat"]] for g in e["geometry"]]) for e in el if e.get("type") == "way" and len(e.get("geometry", [])) >= 2]
    json.dump(ways, open(dst, "w")); log(name, "roads converted:", len(ways)); return dst
TILEFILE = {t: f"N{la:02d}_00_E{lo:03d}_00" for t, (la, lo) in {**TILES, "N31_E076": (31, 76), "N31_E077": (31, 77), "N30_E077": (30, 77)}.items()}

def home_hazard():
    pk = Path("models/a5_home_rf.pkl")
    if pk.exists():
        import joblib; return joblib.load(pk)
    import joblib
    home = HT.load_tile(C.RAW / "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif", (75.9999, 32.0001, 76.9999, 33.0), "home"); X, y, _ = HT.draw(home, 0)
    m = HT.RF(0).fit(X, y); del home; joblib.dump(m, pk); log("home hazard model trained on", len(y)); return m

def prep_tile(name, lat0, lon0):
    f = Path(f"models/a5_tile_{name}.npz")
    if f.exists():
        d = np.load(f); L = {k: d[k] for k in ["dem_f", "slope", "lsm", "tpi", "relief", "dist_stream", "stream"]}; from affine import Affine
        L["transform"] = Affine(30, 0, float(d["x0"]), 0, -30, float(d["y0"])); Ly = fr.Layers(L); Ly.lc = d["lc"]; Ly.has_lc = True; return Ly, d["bad"]
    T = HT.load_tile(C.RAW / f"Copernicus_DSM_COG_10_{TILEFILE[name]}_DEM.tif", (lon0 - 1e-4, lat0 + 1e-4, lon0 + 0.9999, lat0 + 1.0), name)
    g = lambda n: T["stack"][T["names"].index(n)]; rf = home_hazard(); st = T["stack"]; n, H, W = st.shape; lsm = np.zeros((H, W), "float32")
    for r0 in range(0, H, 150): lsm[r0:r0 + 150] = rf.m.predict_proba(np.nan_to_num(st[:, r0:r0 + 150, :].reshape(n, -1).T))[:, 1].reshape(-1, W)
    tf = T["tf"]; lc = landcover(tf, T["dem"].shape, str(C.RAW / f"worldcover_{TILEFILE[name]}.tif"))
    np.savez_compressed(f, dem_f=T["dem"].astype("float32"), slope=g("slope"), lsm=lsm, tpi=g("tpi"), relief=g("relief"), dist_stream=g("dist_stream"), stream=(g("flow_acc_log") > np.log1p(500)), lc=lc, x0=tf.c, y0=tf.f, bad=T["bad"])
    log(name, "layers built", T["dem"].shape, "land cover classes", sorted(np.unique(lc).tolist())[:12]); return prep_tile(name, lat0, lon0)


COST = os.environ.get("A5_COST") == "1"
if COST:
    import a8_cost as AC
    sys.path.insert(0, str(ROOT / "a2")); import a2_lifecycle as LCY
    RBASE = {k: v for k, v in json.load(open("data/raw/pwd_rates_base.json")).items() if not k.startswith("_") and isinstance(v, (int, float))}
    sys.path.insert(0, str(ROOT / "a8")) if str(ROOT / "a8") not in sys.path else None
    RATES25 = dict(rate_m3=310.33, rate_km=5.233e6, rate_rm=19994.0, rate_cd=86640.0)
    BANDS = [(2100, .07, .03), (2401, .15, .06), (2701, .25, .09), (3001, .32, .12), (3301, .48, .15), (3601, .66, .18), (3901, .86, .21), (4201, 1.08, .24), (4501, 1.32, .27), (4801, 1.86, .30)]
    def _sur(z):
        m = k = 0.0
        for lo, a, b in BANDS:
            if z >= lo: m, k = a, b
        return m, k
    def cost_fields(Ly, xy, zs):
        """Structure-aware cost (2025 base items), mean hazard of the home RF along the path, and altitude uplift (30% labour + 30% machinery shares, ASSUMED) averaged over path length."""
        xy = np.asarray(xy, float); c = AC.cost2(Ly, xy, AC.P, zs, RATES25)
        rr = np.clip(((Ly.transform.f - xy[:, 1]) / 30).astype(int), 0, Ly.raw.shape[0] - 1); cc = np.clip(((xy[:, 0] - Ly.transform.c) / 30).astype(int), 0, Ly.raw.shape[1] - 1)
        z = Ly.raw[rr, cc]; seg = np.r_[np.hypot(*np.diff(xy, axis=0).T), 0.0]; up = np.array([0.3 * _sur(v)[0] + 0.3 * _sur(v)[1] for v in z]); w = seg / max(seg.sum(), 1e-9)
        up_mean = float((up * w).sum()); lm = LCY.path_metrics(Ly, xy, Ly.lsm); lc = LCY.lifecycle(lm, RBASE); lc2 = {'lc_' + k: v for k, v in lc.items()}; return dict(**lc2, hz_km=lm['hz_km'], c_total=c["cost_total"], c_per_km=c["cost_per_km"], c_len_km=c["length_km"], c_walls_rm_km=c["wall_rm_per_km"], c_earth=c["cost_earthwork"], c_walls=c["cost_walls"], c_drain=c["cost_drainage"], c_pave=c["cost_pavement"],
                    mean_lsm=float(Ly.lsm[rr, cc].mean()), mean_elev=float(z.mean()), max_elev=float(z.max()), alt_uplift=up_mean, c_total_alt=c["cost_total"] * 1 + (c["cost_earthwork"] + c["cost_walls"] + c["cost_drainage"]) * up_mean + c["cost_pavement"] * up_mean)
realrows = []

# ---- source: home tile roads and layers (as in a1_eval.py)
LyH = S.load_layers(); netH = RN.RoadNet("data/raw/osm_roads_tile.json"); homeXY = select(fast_way_points(netH), [0, 1, 2, 3]); log("home: layers", LyH.raw.shape, "road points", len(homeXY))
rows = []; coefs = {}
for name, (lat0, lon0) in TILES.items():
    Ly, bad = prep_tile(name, lat0, lon0); RN.LON_C, RN.LAT_C = lon0 + 0.5, lat0 + 0.5                         # quadrants of the target tile
    net = RN.RoadNet(convert_roads(name)); cache = fast_way_points(net); log(name, "network", net.n, "nodes", len(net.ways), "roads")
    for seed in range(SEEDS):
        Mtr = S.fit_rsf(LyH, homeXY, NO_ROAD_LC, False, seed=seed); coefs[f"{name} seed{seed} transferred"] = S.describe(Mtr); cell_tr = S.rsf_cell(Ly, Mtr)          # trained on the home tile ONLY
        for q in range(4):
            test = net.trips(N, seed=100 * seed + q, quad=q)
            train = select(cache, [k for k in range(4) if k != q])
            if len(test) < 3 or len(train) < 2000: log(name, "seed", seed, "quad", q, "skipped:", len(test), "trips", len(train), "train points"); continue
            Min = S.fit_rsf(Ly, train, NO_ROAD_LC, False, seed=seed); cell_in = S.rsf_cell(Ly, Min)                                                          # ceiling: trained inside the target tile
            methods = {"Shortest (distance only)": (R.linear_cell(Ly, {**hand, **zero}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0}),
                       "Hand-set weights": (R.linear_cell(Ly, hand), Pm({})), "Calibrated on 10 study-area roads": (R.linear_cell(Ly, cal), Pm(cal)),
                       "Learned, transferred from home tile": (cell_tr, Pm({})), "Learned, in-region (ceiling)": (cell_in, Pm({}))}
            used = 0; zs = ndi.uniform_filter(Ly.raw.astype('float32'), size=5) if COST else None
            for i, tr in enumerate(test):
                r_, c_ = S.xy_to_rc(Ly, tr["xy"])
                if len(r_) < len(tr["xy"]) or bad[r_, c_].any(): continue                                                                                   # trip touches the edge-fill strip
                r0, c0 = r_[:1], c_[:1]; r1, c1 = r_[-1:], c_[-1:]; used += 1
                if COST: realrows.append(dict(tile=name, seed=seed, quad=q, trip=i, km=tr['km'], **cost_fields(Ly, np.asarray(tr['xy']), zs)))
                for mname, (cell, par) in methods.items():
                    path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
                    if path is None: continue
                    pxy = np.array([Ly.xy(a, b) for a, b in path]); rows.append(dict(tile=name, seed=seed, quad=q, trip=i, km=tr["km"], method=mname, **M.all_metrics(Ly, pxy, tr["xy"]), **(cost_fields(Ly, pxy, zs) if COST else {})))
            log(f"{name} seed {seed} quad {q}: {used} trips, {len(train)} in-region training points")
    pd.DataFrame(rows).to_csv(OUT / ("route_transfer_SMOKE.csv" if SMOKE else f"route_transfer_trips{TAG}.csv"), index=False)
if COST: pd.DataFrame(realrows).to_csv(OUT / f'route_transfer_realcost{TAG}.csv', index=False)
df = pd.DataFrame(rows); out = OUT / ("route_transfer_SMOKE" if SMOKE else f"route_transfer{TAG}"); json.dump(coefs, open(f"{out}_coefficients.json", "w"), indent=1)
summ = []; paired = []
for tile, d in df.groupby("tile"):
    per = d.groupby(["method", "seed"])["f150"].mean().unstack()
    for m, r in per.iterrows(): summ.append(dict(tile=tile, method=m, f150_mean=r.mean(), sd_over_seeds=r.std(ddof=1) if len(r) > 1 else np.nan, n_trips=int((d.method == m).sum())))
    piv = d.pivot_table(index=["seed", "quad", "trip"], columns="method", values="f150")
    for a, b in [("Learned, transferred from home tile", "Hand-set weights"), ("Learned, transferred from home tile", "Shortest (distance only)"), ("Learned, transferred from home tile", "Learned, in-region (ceiling)"), ("Learned, in-region (ceiling)", "Hand-set weights")]:
        if a not in piv or b not in piv: continue
        dd = (piv[a] - piv[b]).dropna(); bs = np.random.default_rng(0).choice(dd.values, (2000, len(dd))).mean(1); ps = dd.groupby("seed").mean()
        paired.append(dict(tile=tile, a=a, b=b, mean_diff=dd.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), seed_sd=ps.std(ddof=1) if len(ps) > 1 else np.nan, seeds_a_wins=int((ps > 0).sum()), seeds=len(ps), n_pairs=len(dd)))
pd.DataFrame(summ).round(3).to_csv(f"{out}_summary.csv", index=False); pd.DataFrame(paired).round(3).to_csv(f"{out}_paired.csv", index=False)
print(pd.DataFrame(summ).round(3).to_string()); print(pd.DataFrame(paired).round(3).to_string()); log("done")
