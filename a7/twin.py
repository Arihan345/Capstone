"""A7: the integrated engine. One evaluator scores an alignment on every issue in the proposal, one search generates alignments, one stakeholder step chooses between them.
Evaluator (one path -> one record):  A2 lifecycle (build, maintenance, user, landslide repair + closure)  |  flood exposure (a7_flood screening index)  |  detour and closure-resilience cost, traffic PROXY (a7_network)
   |  road geometry: development length, hairpins, curve radius (a7_geometry, benchmarked on real roads)  |  bridges, tunnel candidates, bypass candidates (a7_engineering)  |  environment and sustainability indicators (a7_env)  |  people served (WorldPop within 1 km).
Search: NSGA-II over 14 router weights, SIX objectives (all minimised): cost, landslide risk, flood exposure, closure resilience, environment, access (minus people served).
Choice: five stakeholder AHP weight sets pick from each pair's non-dominated set (levels are PLACEHOLDER judgments).
Every cost is in A2's PLACEHOLDER relative units; traffic is a proxy; the flood layer is a screening index; hazard is the held-out per-quadrant map (optionally rain-shifted by A3).
Usage: PYTHONPATH=. python a7/twin.py [pairs=6] [pop=32] [gens=12] [--scenario baseline|p90|p95|p99|p95_2050] [--smoke]"""
import sys, json, time, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a2_lifecycle as L, a7_network as NW, a7_engineering as EN, a7_env as EV, a7_flood as FL, a7_geometry as GE, a7_hazards as HZ
from src import config as C, mcda
import rasterio, rasterio.features
from rasterio.warp import reproject, Resampling
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize, unary_union
import geopandas as gpd
from pyproj import Transformer
from scipy import ndimage as ndi
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
SCEN = {"baseline": ("", 1.0), "p90": ("heavy day (p90 of monsoon days)", 1.3), "p95": ("heavy day (p95 of monsoon days)", 1.5), "p99": ("heavy day (p99 of monsoon days)", 2.0), "p95_2050": ("heavy day (p95 of monsoon days)", 1.64)}   # p95_2050: 1.5 x 1.092, the SSP5-8.5 2041-2060 ensemble-median p95 ratio of 6 NEX-GDDP-CMIP6 models (model range 0.92-1.21), see a9/cmip6_factors.json   # flood stage scale per scenario is a PLACEHOLDER
OBJ = ["cost", "landslide_risk", "flood_exposure", "closure_resilience", "environment", "neg_people_served"]
LEVELS = {"Planner": [4, 4, 3, 3, 3, 3], "PWD engineer": [5, 4, 3, 2, 2, 2], "Disaster management": [2, 5, 4, 4, 2, 3], "Environment department": [2, 3, 3, 2, 5, 2], "Local community": [2, 3, 3, 4, 2, 5]}
class Twin:
    def __init__(self, scenario="baseline"):
        self.Ly = Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); self.H, self.W = Ly.raw.shape; self.tf = Ly.transform; self.net = RN.RoadNet("data/raw/osm_roads_tile.json"); self.netw = NW.Network(self.net)
        lsm = folds["lsm_q0"]; name, self.stage = SCEN[scenario]
        if name:
            from a3_rain import RainModel
            j = json.load(open("models/rain_model.json")); rm = RainModel.from_json(j["model"]); d = rm.delta_logit(j["scenarios"][name]["raw_mm"]); q = np.clip(lsm, 1e-6, 1 - 1e-6); lsm = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + d)))
        Ly.lsm = lsm.astype("float32"); self.p = Ly.lsm; fz = np.load("models/flood_index.npz"); self.acc = fz["acc"]; self.flood = FL.index(dict(hand=fz["hand"], area_near=fz["area_near"], slope=Ly.slope, twi=fz["twi"]), self.stage)
        self.prot = self._protected(); pop = np.zeros((self.H, self.W), "float32")
        with rasterio.open("data/raw/hp_pop_100m.tif") as s: reproject(rasterio.band(s, 1), pop, src_transform=s.transform, src_crs=s.crs, src_nodata=-99999.0, dst_transform=self.tf, dst_crs=C.CRS, resampling=Resampling.average, dst_nodata=0)
        self.pop30 = np.nan_to_num(pop) * (900.0 / 7270.0); self.popn = np.clip(np.log1p(ndi.uniform_filter(self.pop30, 11) * 121) / 8.0, 0, 1); self.tree = (Ly.lc == 10); self.built = (Ly.lc == 50)
        SAFE = [k for k in S.LC_CODES if k not in (50, 60)]; M = S.fit_rsf(Ly, self.net.way_points([1, 2, 3]), SAFE, False, seed=0); rsf = S.rsf_cell(Ly, M); self.rsf_n = (rsf / np.median(rsf)).astype("float32")
        self.RATES = L.RATES; self.pv = L.pv_factor(self.RATES["disc"], self.RATES["years"]); self.BASE = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.10, hard_w=300.0, earth_w=1.324, cross_pen=5.079, smooth=3, g_des=0.08, rf=0.0)
        self.hz = HZ.Hazards(Ly); self.bench = GE.benchmark(Ly, [t["xy"] for t in self.net.trips(60, min_km=6, max_km=16, seed=3, quad=0, bbox=(76.15, 32.05, 76.45, 32.35), min_direct=0.3)]); self.tr = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True); log("twin ready; scenario", scenario, "| protected cells", int(self.prot.sum()), "| people in tile", int(self.pop30.sum()))
    def _protected(self):
        polys = []
        import os
        for e in [e for f in ("data/raw/osm_protected_hp.json", "data/raw/osm_forest_study.json") if os.path.exists(f) for e in json.load(open(f))["elements"]]:
            if e["type"] == "way" and e.get("geometry") and len(e["geometry"]) > 3:
                pts = [(p["lon"], p["lat"]) for p in e["geometry"]]
                if pts[0] == pts[-1]: polys.append(Polygon(pts))
            elif e["type"] == "relation":
                ls = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in e.get("members", []) if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry") and len(m["geometry"]) > 1]
                if ls: polys += list(polygonize(unary_union(linemerge(ls))))
        g = gpd.GeoSeries([q.buffer(0) for q in polys], crs="EPSG:4326").to_crs(C.CRS)
        return rasterio.features.rasterize(((geom, 1) for geom in g if not geom.is_empty), out_shape=(self.H, self.W), transform=self.tf, fill=0, dtype="uint8").astype(bool)
    # ---------- evaluator ----------
    GW = 0.5   # gully-span charge weight (cells of bridge/fill depth)
    G_DES = 0.08   # design gradient for the feasibility check (IRC mountainous/steep 6-8%; tested at 6/8/10%)
    def feasibility(self, pts, length_km, build):
        """Technical feasibility: a road cannot climb or descend faster than the design gradient, so it needs at least (ascent+descent)/g of length.
        Shortfall = extra length the alignment would need (switchbacks / detours); charged at the route's own build cost per km."""
        if not hasattr(self, "_zs"): self._zs = ndi.uniform_filter(self.Ly.raw.astype("float32"), size=5)
        col = np.clip(((pts[:, 0] - self.tf.c) / 30).astype(int), 0, self.W - 1); row = np.clip(((self.tf.f - pts[:, 1]) / 30).astype(int), 0, self.H - 1)
        z = ndi.uniform_filter1d(self._zs[row, col].astype(float), 3); dz = np.diff(z); asc, desc = float(np.clip(dz, 0, None).sum()), float(np.clip(-dz, 0, None).sum())
        need = (asc + desc) / self.G_DES / 1000; short = max(0.0, need - length_km)
        return dict(ascent_m=asc, descent_m=desc, required_km=need, feas_ratio=length_km / max(need, 1e-6), shortfall_km=short), short * build / max(length_km, 1e-6)
    def evaluate_path(self, xy):
        Ly = self.Ly; xy = np.asarray(xy, float); m = L.path_metrics(Ly, xy, self.p); lc = L.lifecycle(m, self.RATES); pts = L.resample(xy)
        eng = EN.assess(Ly, self.acc, pts, {**self.RATES, "pv": self.pv, "stage": self.stage}); env = EV.assess(Ly, self.prot, pts, m["earthwork_index"]); r = np.clip(((pts[:, 0] - self.tf.c) / 30).astype(int), 0, self.W - 1); q = np.clip(((self.tf.f - pts[:, 1]) / 30).astype(int), 0, self.H - 1)
        km = np.maximum(np.hypot(*np.diff(pts, axis=0).T), 1e-6) / 1000; fl = self.flood[q[1:], r[1:]]; flood_exp = float((km * np.clip(fl - 0.5, 0, None) * 2).sum()); flood_high_km = float(km[fl > 0.8].sum())
        fe, fcost = self.feasibility(pts, m["length_km"], lc["build"])
        net = NW.assess(self.netw, self.pop30, self.tf, pts, m["length_km"], lc["events_per_year"], self.pv)
        r0, r1, c0, c1 = max(q.min() - 40, 0), min(q.max() + 41, self.H), max(r.min() - 40, 0), min(r.max() + 41, self.W); mk = np.zeros((r1 - r0, c1 - c0), bool); mk[q - r0, r - c0] = True; served = float(self.pop30[r0:r1, c0:c1][ndi.binary_dilation(mk, iterations=33)].sum())
        geo, self.last_line, gcost = GE.assess(Ly, xy, self.RATES, self.pv, self.bench); hzd, hcost, hrisk = self.hz.assess(pts); cost = lc["build"] + lc["maint"] + lc["user"] + eng["bridge_cost"] + eng["gorge_cost"] + gcost + hcost + fcost; f = np.array([cost, lc["repair"] + lc["closure"] + hrisk, flood_exp, net["closure_detour_cost"], env["env_index"], -served])
        info = dict(length_km=m["length_km"], earthwork_index=m["earthwork_index"], grade_excess_km=m["grade_excess_km"], build=lc["build"], maint=lc["maint"], user=lc["user"], repair=lc["repair"], closure=lc["closure"], flood_high_km=flood_high_km, people_served=served,
                    **geo, **hzd, **fe, **{k: v for k, v in eng.items() if k != "tunnel_candidates"}, tunnel_options=eng["tunnel_candidates"], **env, **net)
        return f, info
    # ---------- search ----------
    NAMES = ["w_slope", "w_lsm", "w_ridge", "w_valley", "w_stream", "w_relief", "w_rsf", "w_prot", "w_tree", "w_pop", "w_flood", "w_settle", "w_len", "grade_scale"]
    LO = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.05, 0.3]); HI = np.array([2, 2, 1, 1, 1, 1, 2, 4, 1, 1, 2, 2, 1.5, 3])
    def cell(self, x):
        w = dict(zip(self.NAMES, x)); Ly = self.Ly
        c = (w["w_slope"] * Ly.constr + w["w_lsm"] * self.p + w["w_ridge"] * Ly.ridge + w["w_valley"] * Ly.valley + w["w_stream"] * Ly.near_stream + w["w_relief"] * Ly.relief + w["w_rsf"] * self.rsf_n + w["w_prot"] * self.prot
             + w["w_tree"] * self.tree + w["w_pop"] * (1 - self.popn) + w["w_flood"] * self.flood + w["w_settle"] * self.built + w["w_len"] + 1e-3)
        if getattr(self, "GW", 0.0) > 0:
            if not hasattr(self, "_gd"): zz = ndi.uniform_filter(self.Ly.raw.astype("float32"), size=3); self._gd = np.clip(ndi.grey_closing(zz, size=(13, 13)) - zz, 0, None) / 30.0   # depth a bridge/fill must span, in cells (30 m)
            c = c + self.GW * self._gd
        return c.astype("float32"), {**self.BASE, "grade_w": self.BASE["grade_w"] * w["grade_scale"], "hard_w": self.BASE["hard_w"] * w["grade_scale"]}
    def route(self, x, s, t):
        c, P = self.cell(x); path = R.route(self.Ly, c, s, t, P, margin=60); return None if path is None else np.array([self.tf * (cc + .5, rr + .5) for rr, cc in path])
    def preset(self, **kw):
        x = np.zeros(len(self.NAMES)); x[self.NAMES.index("grade_scale")] = 1.0; x[self.NAMES.index("w_len")] = 0.2
        for k, v in kw.items(): x[self.NAMES.index(k)] = v
        return x
    def presets(self):
        return {"Shortest": self.preset(w_len=1.0, grade_scale=0.3), "Hand-set": self.preset(w_slope=0.5, w_lsm=0.5), "Learned (A1)": self.preset(w_rsf=1.0, w_len=0.0), "Risk-averse": self.preset(w_slope=0.5, w_lsm=2.0, w_flood=1.0),
                "Environment-first": self.preset(w_slope=0.5, w_prot=4.0, w_tree=1.0), "Access-first": self.preset(w_slope=0.5, w_pop=1.0), "Flood-averse": self.preset(w_slope=0.5, w_flood=2.0), "Bypass settlements": self.preset(w_slope=0.5, w_settle=2.0)}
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
def nsga2(T, s, t, rng, presets, POP, GEN):
    cache = {}
    def ev(x):
        pxy = T.route(x, s, t)
        return None if pxy is None else (*T.evaluate_path(pxy), pxy)
    X = [T.LO + (T.HI - T.LO) * rng.random(len(T.LO)) for _ in range(POP - len(presets))] + list(presets); E = [ev(x) for x in X]; k = [i for i, e in enumerate(E) if e is not None]; X, E = [X[i] for i in k], [E[i] for i in k]
    for g in range(GEN):
        F = np.array([e[0] for e in E]); fr_ = nd_sort(F); rank = np.zeros(len(F), int); cd = np.zeros(len(F))
        for kk, f in enumerate(fr_): rank[f] = kk; cd[f] = crowd(F[f])
        def pick():
            a, b = rng.integers(len(X), size=2); return a if (rank[a], -cd[a]) < (rank[b], -cd[b]) else b
        kids = []
        while len(kids) < POP:
            p1, p2 = X[pick()], X[pick()]; u = rng.random(len(T.LO)); beta = np.where(u <= .5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16)); c = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
            mut = rng.random(len(T.LO)) < 1.5 / len(T.LO); c = np.where(mut, c + rng.normal(0, 0.15, len(T.LO)) * (T.HI - T.LO), c); kids.append(np.clip(c, T.LO, T.HI))
        KE = [ev(x) for x in kids]; ok = [i for i, e in enumerate(KE) if e is not None]; X += [kids[i] for i in ok]; E += [KE[i] for i in ok]
        F = np.array([e[0] for e in E]); sel = []
        for f in nd_sort(F):
            if len(sel) + len(f) <= POP: sel += f
            else: sel += [f[i] for i in np.argsort(-crowd(F[f]))[:POP - len(sel)]]; break
        X, E = [X[i] for i in sel], [E[i] for i in sel]
    F = np.array([e[0] for e in E]); fr_ = nd_sort(F)[0]; return [X[i] for i in fr_], [E[i] for i in fr_]
def matrix(l): return np.array([[mcda._saaty(a / b) for b in l] for a in l], float)
def stakeholder_weights(): return {k: mcda.ahp_weights(matrix(v)) for k, v in LEVELS.items()}, {k: mcda.consistency_ratio(matrix(v)) for k, v in LEVELS.items()}
def choose(F, w):
    N = (F - F.min(0)) / np.where(np.ptp(F, 0) == 0, 1, np.ptp(F, 0)); return int(np.argmin(N @ w))
def pick_pairs(T, n):
    study = (76.15, 32.05, 76.45, 32.35); trips = T.net.trips(n * 6, min_km=6, max_km=16, seed=11, quad=0, bbox=study, min_direct=0.3); out = []
    for tr in trips:
        d = float(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000); out.append((tr["km"] / max(d, 1e-6), tr))
    winding = [tr for ratio, tr in sorted(out, key=lambda z: -z[0]) if ratio >= 1.3]; rest = [tr for ratio, tr in out if ratio < 1.3]
    return (winding + rest)[:n], len(winding)
def ll(T, xy, step=3): p = np.asarray(xy)[::step]; p = np.vstack([p, np.asarray(xy)[-1:]]); lon, lat = T.tr.transform(p[:, 0], p[:, 1]); return [[round(float(a), 5), round(float(b), 5)] for a, b in zip(lon, lat)]
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; NP, POP, GEN = (int(a[0]) if len(a) > 0 else 6), (int(a[1]) if len(a) > 1 else 32), (int(a[2]) if len(a) > 2 else 12); smoke = "--smoke" in sys.argv
    scen = sys.argv[sys.argv.index("--scenario") + 1] if "--scenario" in sys.argv else "baseline"
    if smoke: NP, POP, GEN = 1, 12, 2
    T = Twin(scen); W, CR = stakeholder_weights(); pairs, nwind = pick_pairs(T, NP); log(len(pairs), "origin-destination pairs;", nwind, "have an existing road at least 1.3 times longer than the straight line"); rng = np.random.default_rng(0); out = []; PR = T.presets(); rows = []
    for k, tr in enumerate(pairs):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
        fr_real, inf_real = T.evaluate_path(tr["xy"]); pres = {}
        for n, x in PR.items():
            pxy = T.route(x, s, t)
            if pxy is not None: pres[n] = (*T.evaluate_path(pxy), pxy)
        Xf, Ef = nsga2(T, s, t, rng, list(PR.values()), POP, GEN); F = np.array([e[0] for e in Ef]); pf = {n: v[0] for n, v in pres.items()}
        dom = {n: any(dominates(f, v) for f in F) for n, v in pf.items()}; picks = {sname: choose(F, w) for sname, w in W.items()}
        log(f"pair {k}: real road {tr['km']:.1f} km; front {len(F)}; presets dominated {sum(dom.values())}/{len(dom)}; real road dominated {any(dominates(f, fr_real) for f in F)}; distinct stakeholder picks {len(set(picks.values()))}")
        rec = dict(pair=k, scenario=scen, real=dict(f=dict(zip(OBJ, map(float, fr_real))), info=inf_real, path=ll(T, tr["xy"]), km=tr["km"]),
                   presets={n: dict(f=dict(zip(OBJ, map(float, v[0]))), info=v[1], path=ll(T, v[2])) for n, v in pres.items()}, preset_dominated=dom,
                   front=[dict(f=dict(zip(OBJ, map(float, e[0]))), info=e[1], path=ll(T, e[2]), weights=dict(zip(T.NAMES, map(float, x)))) for x, e in zip(Xf, Ef)], stakeholder_pick={s_: int(i) for s_, i in picks.items()})
        out.append(rec); rows.append(dict(pair=k, front=len(F), presets_dominated=int(sum(dom.values())), presets=len(dom), real_dominated=bool(any(dominates(f, fr_real) for f in F)), distinct_picks=len(set(picks.values()))))
    tag = ("_smoke" if smoke else "") + ("" if scen == "baseline" else "_" + scen); json.dump(dict(objectives=OBJ, stakeholder_levels=LEVELS, stakeholder_weights={k: v.round(4).tolist() for k, v in W.items()}, consistency_ratio={k: round(float(v), 4) for k, v in CR.items()},
        notes="costs are A2 placeholder relative units; traffic is a proxy; flood is a screening index; stakeholder levels are placeholders", pairs=out), open(f"a7/results/twin_report{tag}.json", "w"))
    print(pd.DataFrame(rows).to_string())
