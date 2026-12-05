"""A7 on the three new Himachal tiles: the integrated planning twin (six objectives, NSGA-II, five stakeholder picks) run in a road-dense 0.3 degree window of N32E077, N31E078 and N32E078.
Design mirrors the home study area: window B is where the twin is evaluated; window A (same tile, no overlap with B) is where the road-preference model is fitted, so the evaluation roads are not in its training data.
Hazard = Random Forest trained on the home-tile inventory (a5 cache, 14 terrain features) and applied here; nothing from the new tile's landslide records is used. Baseline rain scenario only (the A3 rain model is not tested in the cold desert).
Flood = screening index (a7_flood.compute). Land cover = WorldCover. Protected areas = OSM HP extract (no forest layer outside the home study area). Costs are the A2 placeholder relative units; stakeholder levels are placeholders.
Usage: PYTHONPATH=. python a7/twin_tile.py N32E077 [pairs=5] [pop=32] [gens=12]  (writes a7/results/twin_report_<tile>.json and models/twin_<tile>/ cache)"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
TILE = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 5; POP = int(sys.argv[3]) if len(sys.argv) > 3 else 32; GEN = int(sys.argv[4]) if len(sys.argv) > 4 else 12
LA, LO = int(TILE[1:3]), int(TILE[4:7]); NAME = f"N{LA}_00_E{LO:03d}_00"
import a1_roadnet as RN
RN.LAT_C, RN.LON_C = 999.0, 999.0     # every road node falls in quadrant 0: the home-tile quadrant split does not apply here
import a1_router as R, a1_rsf as S, a2_lifecycle as L, a7_network as NW, a7_flood as FL, a7_geometry as GE, a7_hazards as HZ, twin as TW
from src import config as C, grid, features, fastroute as fr
from a1_tile_prep import landcover
from sklearn.ensemble import RandomForestClassifier
from rasterio.transform import Affine
import rasterio, rasterio.features
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
ROADS = f"data/raw/osm_roads_{NAME}.json"; DEM = f"Copernicus_DSM_COG_10_{NAME}_DEM.tif"; WC = f"data/raw/worldcover_{NAME}.tif"; CACHE = f"models/twin_{TILE}"; os.makedirs(CACHE, exist_ok=True)
def convert_roads():
    dst = f"{CACHE}/roads.json"
    if not os.path.exists(dst):
        el = json.load(open(ROADS))["elements"]; ways = [dict(id=e["id"], tags=e.get("tags", {}), coords=[[g["lon"], g["lat"]] for g in e["geometry"]]) for e in el if e.get("type") == "way" and len(e.get("geometry", [])) >= 2]; json.dump(ways, open(dst, "w"))
    return dst
def windows(net, size=0.3):
    ll = net.node_ll; lo0, la0 = LO + 0.02, LA + 0.02; step = 0.05; cands = []
    for a in np.arange(lo0, LO + 1 - size - 0.02 + 1e-9, step):
        for b in np.arange(la0, LA + 1 - size - 0.02 + 1e-9, step):
            n = int(((ll[:, 0] >= a) & (ll[:, 0] < a + size) & (ll[:, 1] >= b) & (ll[:, 1] < b + size)).sum()); cands.append((n, round(a, 3), round(b, 3)))
    cands.sort(reverse=True); B = cands[0]; A = next(c for c in cands if abs(c[1] - B[1]) >= size or abs(c[2] - B[2]) >= size); return B, A
def layers(box, tag, rf):
    cf = f"{CACHE}/layers_{tag}.npz"
    if not os.path.exists(cf):
        grid.BBOX_WGS84 = box; dem, tf, stack, names = features.build_stack_buffered(C.RAW / DEM); g = lambda n: stack[names.index(n)]; H, W = dem.shape; lsm = np.zeros((H, W), "float32")
        for r0 in range(0, H, 150): lsm[r0:r0 + 150] = rf.predict_proba(np.nan_to_num(stack[:, r0:r0 + 150, :].reshape(len(names), -1).T))[:, 1].reshape(-1, W)
        np.savez_compressed(cf, dem_f=np.nan_to_num(dem, nan=float(np.nanmedian(dem))).astype("float32"), slope=g("slope"), lsm=lsm, tpi=g("tpi"), relief=g("relief"), dist_stream=g("dist_stream"), stream=(g("flow_acc_log") > np.log1p(500)), lc=landcover(tf, dem.shape, WC), x0=tf.c, y0=tf.f); del stack
    d = np.load(cf); Lr = {k: d[k] for k in ["dem_f", "slope", "lsm", "tpi", "relief", "dist_stream", "stream"]}; Lr["transform"] = Affine(30, 0, float(d["x0"]), 0, -30, float(d["y0"]))
    Ly = fr.Layers(Lr); Ly.lc = d["lc"]; Ly.has_lc = bool(d["lc"].any()); return Ly
class TwinTile(TW.Twin):
    def __init__(self, Ly, LyA, net, box):
        from scipy import ndimage as ndi
        self.Ly = Ly; self.H, self.W = Ly.raw.shape; self.tf = Ly.transform; self.net = net; self.netw = NW.Network(net); self.box = box; self.stage = 1.0
        Ly.lsm = Ly.lsm.astype("float32"); self.p = Ly.lsm; c = FL.compute(Ly); self.acc = c["acc"]; self.flood = FL.index(dict(hand=c["hand"], area_near=c["area_near"], slope=Ly.slope, twi=c["twi"]), self.stage)
        self.prot = self._protected(); pop = np.zeros((self.H, self.W), "float32")
        with rasterio.open("data/raw/hp_pop_100m.tif") as s: reproject(rasterio.band(s, 1), pop, src_transform=s.transform, src_crs=s.crs, src_nodata=-99999.0, dst_transform=self.tf, dst_crs=C.CRS, resampling=Resampling.average, dst_nodata=0)
        self.pop30 = np.nan_to_num(pop) * (900.0 / 7270.0); self.popn = np.clip(np.log1p(ndi.uniform_filter(self.pop30, 11) * 121) / 8.0, 0, 1); self.tree = (Ly.lc == 10); self.built = (Ly.lc == 50)
        SAFE = [k for k in S.LC_CODES if k not in (50, 60)]; M = S.fit_rsf(LyA, net.way_points([0]), SAFE, False, seed=0); rsf = S.rsf_cell(Ly, M); self.rsf_n = (rsf / np.median(rsf)).astype("float32"); self.rsf_info = dict(n_used=M["n_used"])
        self.RATES = L.RATES; self.pv = L.pv_factor(self.RATES["disc"], self.RATES["years"]); self.BASE = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.10, hard_w=300.0, earth_w=1.324, cross_pen=5.079, smooth=3, g_des=0.08, rf=0.0)
        self.hz = HZ.Hazards(Ly)
        from pyproj import Transformer
        tr = []
        for mn in (6, 4, 3):
            tr = net.trips(60, min_km=mn, max_km=16, seed=3, quad=0, bbox=box, min_direct=0.3)
            if len(tr) >= 8: break
        self.bench_n = len(tr); self.bench = GE.benchmark(Ly, [t["xy"] for t in tr]); self.tr = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True)
        log("twin ready:", TILE, "| window", box, "| protected cells", int(self.prot.sum()), "| people", int(self.pop30.sum()), "| benchmark trips", self.bench_n, "| RSF used cells", M["n_used"])
if __name__ == "__main__":
    z = np.load("a5/results/_cache/home.npz", allow_pickle=True); X = np.vstack([z[f"X{i}"] for i in range(2)]); y = np.r_[z["y0"], z["y1"]]; ok = np.isfinite(X).all(1)
    rf = RandomForestClassifier(300, n_jobs=2, class_weight="balanced", random_state=0).fit(X[ok], y[ok]); log("home-tile hazard RF trained on", int(ok.sum()), "samples")
    net = RN.RoadNet(convert_roads()); B, A = windows(net); log("window B (evaluate)", B, "window A (fit road preference)", A)
    boxB = (B[1], B[2], B[1] + 0.3, B[2] + 0.3); boxA = (A[1], A[2], A[1] + 0.3, A[2] + 0.3)
    LyA = layers(boxA, "A", rf); LyB = layers(boxB, "B", rf); T = TwinTile(LyB, LyA, net, boxB); W, CR = TW.stakeholder_weights()
    trips = net.trips(NP * 8, min_km=6, max_km=16, seed=11, quad=0, bbox=boxB, min_direct=0.3)
    if len(trips) < NP: trips = net.trips(NP * 8, min_km=4, max_km=16, seed=11, quad=0, bbox=boxB, min_direct=0.3)
    sc = []
    for tr in trips: d = float(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000); sc.append((tr["km"] / max(d, 1e-6), tr))
    winding = [t for r, t in sorted(sc, key=lambda q: -q[0]) if r >= 1.3]; rest = [t for r, t in sc if r < 1.3]; pairs = (winding + rest)[:NP]; log(len(pairs), "pairs;", len(winding), "winding")
    rng = np.random.default_rng(0); out = []; PR = T.presets(); rows = []; OBJ = TW.OBJ
    for k, tr in enumerate(pairs):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:])
        if len(r0) == 0 or len(r1) == 0: continue
        s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0])); fr_real, inf_real = T.evaluate_path(tr["xy"]); pres = {}
        for n, x in PR.items():
            pxy = T.route(x, s, t)
            if pxy is not None: pres[n] = (*T.evaluate_path(pxy), pxy)
        Xf, Ef = TW.nsga2(T, s, t, rng, list(PR.values()), POP, GEN); F = np.array([e[0] for e in Ef]); pf = {n: v[0] for n, v in pres.items()}
        dom = {n: any(TW.dominates(f, v) for f in F) for n, v in pf.items()}; picks = {sn: TW.choose(F, w) for sn, w in W.items()}; rd = bool(any(TW.dominates(f, fr_real) for f in F))
        log(f"pair {k}: real road {tr['km']:.1f} km; front {len(F)}; presets dominated {sum(dom.values())}/{len(dom)}; real road dominated {rd}; distinct picks {len(set(picks.values()))}")
        out.append(dict(pair=k, scenario="baseline", real=dict(f=dict(zip(OBJ, map(float, fr_real))), info=inf_real, path=TW.ll(T, tr["xy"]), km=tr["km"]), presets={n: dict(f=dict(zip(OBJ, map(float, v[0]))), info=v[1], path=TW.ll(T, v[2])) for n, v in pres.items()}, preset_dominated=dom,
                       front=[dict(f=dict(zip(OBJ, map(float, e[0]))), info=e[1], path=TW.ll(T, e[2]), weights=dict(zip(T.NAMES, map(float, x)))) for x, e in zip(Xf, Ef)], stakeholder_pick={s_: int(i) for s_, i in picks.items()}))
        rows.append(dict(tile=TILE, pair=k, real_km=round(tr["km"], 1), front=len(F), presets_dominated=int(sum(dom.values())), presets=len(dom), real_dominated=rd, distinct_picks=len(set(picks.values()))))
        json.dump(dict(tile=TILE, window=boxB, objectives=OBJ, stakeholder_levels=TW.LEVELS, stakeholder_weights={k_: v.round(4).tolist() for k_, v in W.items()}, consistency_ratio={k_: round(float(v), 4) for k_, v in CR.items()},
            notes="costs are A2 placeholder relative units; traffic is a proxy; flood is a screening index; stakeholder levels are placeholders; hazard = home-tile Random Forest; baseline rain only; road preference fitted in a separate window of the same tile", pairs=out), open(f"a7/results/twin_report_{TILE}.json", "w"))
        pd.DataFrame(rows).to_csv(f"a7/results/twin_tile_{TILE}_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string())
