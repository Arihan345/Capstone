"""A4 console data: sample routes (real road, shortest, hand-set, learned, lifecycle, blend) for held-out trips, their cost and hazard under each A3 rain scenario,
a quantised hazard and elevation raster for the map, and the result tables. Output: site/console_data.json.
Usage: PYTHONPATH=. python a4/a4_export.py [--rates data/raw/pwd_rates.json]"""
import sys, json, base64, argparse, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "."]
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a1_metrics as M, a2_lifecycle as L
from a3_rain import RainModel
from src import fastroute as fr
from pyproj import Transformer
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument("--rates", default=None); ap.add_argument("--out", default="site/console_data.json"); ap.add_argument("--per", type=int, default=2); a = ap.parse_args()
RATES = {**L.RATES, **(json.load(open(a.rates)) if a.rates else {})}
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); net = RN.RoadNet("data/raw/osm_roads_tile.json")
rj = json.load(open("models/rain_model.json")); rm = RainModel.from_json(rj["model"])
SC = [dict(name=k, delta=float(rm.delta_logit(v["raw_mm"])), odds=float(v["odds_ratio"])) for k, v in rj["scenarios"].items()]
sig = lambda z: 1 / (1 + np.exp(-z)); lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
H, W = Ly.raw.shape; ST = 8
# map rasters: hazard from the fold map of each pixel's own quadrant (the held-out map), elevation for shading
rr = np.arange(0, H, ST); cc = np.arange(0, W, ST); to_ll = Transformer.from_crs(Ly.crs if hasattr(Ly, "crs") else "EPSG:32643", "EPSG:4326", always_xy=True)
X = Ly.transform.c + (cc + .5) * 30; Y = Ly.transform.f - (rr + .5) * 30; XX, YY = np.meshgrid(X, Y); LON, LAT = to_ll.transform(XX, YY); Q = RN.quadrant(LON, LAT)
haz = np.zeros(Q.shape, "float32")
for q in range(4): m = Q == q; haz[m] = folds[f"lsm_q{q}"][np.ix_(rr, cc)][m]
elev = Ly.raw[np.ix_(rr, cc)].astype("float32"); e0, e1 = np.nanpercentile(elev, 1), np.nanpercentile(elev, 99)
b64 = lambda arr: base64.b64encode(arr.astype("uint8").tobytes()).decode()
ras = dict(h=Q.shape[0], w=Q.shape[1], x0=float(Ly.transform.c), y0=float(Ly.transform.f), step_m=ST * 30, hazard=b64(np.clip(np.nan_to_num(haz) * 255, 0, 255)), elev=b64(np.clip((elev - e0) / (e1 - e0) * 255, 0, 255)), elev_range=[float(e0), float(e1)],
           lon_lo=float(LON.min()), lon_hi=float(LON.max()), lat_lo=float(LAT.min()), lat_hi=float(LAT.max()))
hand = {**fr.DEFAULT}; base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1); zero = {k: 0 for k in ("w_slope", "w_lsm", "w_ridge", "w_valley", "w_stream", "w_relief", "slope_w")}
SAFE_LC = [k for k in S.LC_CODES if k not in (50, 60)]; STUDY = (76.15, 32.05, 76.45, 32.35); LP = L.lifecycle_router_params(RATES)
trips = []
for q in range(4):
    lsm = folds[f"lsm_q{q}"]; Ly.lsm = lsm
    test = (net.trips(a.per, seed=7, quad=q, bbox=STUDY) if q == 0 else []) + net.trips(a.per, seed=11 + q, quad=q)
    train_xy = net.way_points([k for k in range(4) if k != q]); m_safe = S.fit_rsf(Ly, train_xy, SAFE_LC, False, seed=0); rsf = S.rsf_cell(Ly, m_safe); mR = float(np.median(rsf))
    life = L.lifecycle_cell(lsm, RATES); mL = float(np.median(life)); f = 0.5 / mL
    methods = {"Shortest": (R.linear_cell(Ly, {**hand, **zero}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0}), "Hand-set weights": (R.linear_cell(Ly, hand), base), "Learned (A1)": (rsf, base),
               "Lifecycle-optimal (A2)": (life, {**base, **LP}), "Blend 50%": (f * life + (0.5 / mR) * rsf, {**base, **{k: (v * f if k in ("grade_w", "hard_w", "earth_w", "cross_pen") else v) for k, v in LP.items()}})}
    for i, tr in enumerate(test):
        r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
        if not (len(r0) and len(r1)): continue
        paths = {"Real road": tr["xy"]}
        for name, (cell, par) in methods.items():
            pth = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
            if pth is not None: paths[name] = np.array([Ly.xy(u, v) for u, v in pth])
        if len(paths) < 6: continue
        names = list(paths); out = []
        for n in names:
            per = []
            for s in SC:
                p = sig(lg(lsm) + s["delta"]); mt = L.path_metrics(Ly, paths[n], p); c = L.lifecycle(mt, RATES)
                per.append(dict(hz_km=round(mt["hz_km"], 3), total=round(c["total"], 3), repair=round(c["repair"], 3), build=round(c["build"], 3), maint=round(c["maint"], 3), closure=round(c["closure"], 3), user=round(c["user"], 3), events=round(c["events_per_year"], 4)))
            m0 = L.path_metrics(Ly, paths[n], lsm)
            out.append(dict(method=n, f150=round(1.0 if n == "Real road" else M.all_metrics(Ly, paths[n], tr["xy"])["f150"], 3), length_km=round(m0["length_km"], 2), stream_crossings=m0["stream_crossings"], grade_excess_km=round(m0["grade_excess_km"], 3),
                            pts=np.round(paths[n][::2], 0).astype(int).tolist(), sc=per))
        ll = to_ll.transform(tr["xy"][[0, -1], 0], tr["xy"][[0, -1], 1])
        trips.append(dict(id=len(trips), quad=q, in_study_area=bool(q == 0 and STUDY[0] <= ll[0][0] <= STUDY[2] and STUDY[1] <= ll[1][0] <= STUDY[3]), km=round(tr["km"], 1), methods=out))
        print("trip", len(trips), "quad", q, round(tr["km"], 1), "km", flush=True)

# ---- basemap per trip: hillshade (60 m), stream mask (30 m, bit-packed), existing OSM roads, places, bridges, clinics ----
tf = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
allways = json.load(open("data/raw/osm_roads_tile.json")); ctx = json.load(open("data/raw/osm_context.json"))
MAJ = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"}; MIN = {"tertiary", "unclassified", "residential", "tertiary_link"}
W_xy = []
for w in allways:
    aa = np.array(w["coords"]); x, y = tf.transform(aa[:, 0], aa[:, 1]); W_xy.append((0 if w["tags"].get("highway") in MAJ else 1 if w["tags"].get("highway") in MIN else 2, np.c_[x, y]))
pl = [(p, *tf.transform(p["lon"], p["lat"])) for p in ctx["places"] if p.get("name") and p.get("place") in ("city", "town", "village")]
br = np.array(tf.transform(*np.array(ctx["bridges"]).T)).T if len(ctx["bridges"]) else np.zeros((0, 2))
cl = [(f, *tf.transform(f["lon"], f["lat"])) for f in ctx["facilities"] if f.get("kind") in ("hospital", "clinic") and f.get("lon") is not None]
def hillshade(z, res=30.0):
    dzdx = np.gradient(z, axis=1) / res; dzdn = -np.gradient(z, axis=0) / res; nrm = np.sqrt(dzdx ** 2 + dzdn ** 2 + 1)
    az, alt = np.radians(315), np.radians(45); L = np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])
    return np.clip((-dzdx * L[0] - dzdn * L[1] + L[2]) / nrm, 0, 1)
for t in trips:
    pts = np.vstack([np.array(m["pts"]) for m in t["methods"]]); x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    w = (x1 - x0) * 1.25 + 1500; h = (y1 - y0) * 1.25 + 1500; vw = max(w, h * 4 / 3); vh = vw * 3 / 4; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, X1, Y0, Y1 = cx - vw / 2, cx + vw / 2, cy - vh / 2, cy + vh / 2
    c0 = max(int((X0 - Ly.transform.c) / 30), 0); c1 = min(int((X1 - Ly.transform.c) / 30) + 1, W); r0 = max(int((Ly.transform.f - Y1) / 30), 0); r1 = min(int((Ly.transform.f - Y0) / 30) + 1, H)
    z = np.nan_to_num(Ly.raw[r0:r1, c0:c1].astype("float32"), nan=float(np.nanmean(Ly.raw))); hs = hillshade(z); lo, hi = np.percentile(hs, [2, 98]); hs = np.clip((hs - lo) / (hi - lo + 1e-6), 0, 1)
    hs2 = ndi.uniform_filter(hs, 2)[::2, ::2]; msk = Ly.stream[r0:r1, c0:c1].astype(bool)
    lab, nl = ndi.label(msk, structure=np.ones((3, 3))); sizes = np.bincount(lab.ravel()); keep = sizes >= 25; keep[0] = False; msk = keep[lab]   # drop tiny headwater fragments
    roads = []
    for cls, aa in W_xy:
        if aa[:, 0].max() < X0 or aa[:, 0].min() > X1 or aa[:, 1].max() < Y0 or aa[:, 1].min() > Y1: continue
        bb = aa[::2] if len(aa) > 4 else aa
        if len(aa) > 4 and (len(aa) - 1) % 2: bb = np.vstack([bb, aa[-1:]])
        roads.append([cls, np.round(bb).astype(int).ravel().tolist()])
    inb = lambda x, y: X0 <= x <= X1 and Y0 <= y <= Y1
    t["base"] = dict(cx=float(cx), cy=float(cy), vw=float(vw), vh=float(vh), hs_x0=float(Ly.transform.c + c0 * 30), hs_y0=float(Ly.transform.f - r0 * 30), hs_h=int(hs2.shape[0]), hs_w=int(hs2.shape[1]), hs=b64(np.clip(hs2 * 255, 0, 255)),
                     st_x0=float(Ly.transform.c + c0 * 30), st_y0=float(Ly.transform.f - r0 * 30), st_h=int(msk.shape[0]), st_w=int(msk.shape[1]), st=base64.b64encode(np.packbits(msk.ravel()).tobytes()).decode(),
                     roads=roads, places=[[round(x), round(y), p["name"], p["place"]] for p, x, y in pl if inb(x, y)][:25], bridges=[[round(x), round(y)] for x, y in br if inb(x, y)], clinics=[[round(x), round(y), f["kind"]] for f, x, y in cl if inb(x, y)])
    print("base trip", t["id"] + 1, round(len(json.dumps(t["base"])) / 1e3), "KB", flush=True)
rd = lambda p: pd.read_csv(p).round(4).astype(object).where(lambda x: x.notna(), None).to_dict("records")
a1q = pd.read_csv("a1/results/summary_quadrant.csv", header=[0, 1], index_col=0); a1s = pd.read_csv("a1/results/summary_study_area.csv", header=[0, 1], index_col=0)
a1 = lambda d: [dict(method=i, f150=float(r[("f150", "mean")]), sd=float(r[("f150", "sd_over_seeds")]), f300=float(r[("f300", "mean")]), prec=float(r[("prec150", "mean")]), rec=float(r[("rec150", "mean")])) for i, r in d.iterrows() if isinstance(i, str) and i != "method"]
man = json.load(open("data/manifest.json"))
res = dict(rates=RATES, scenarios=SC, raster=ras, trips=trips, a1_quadrant=a1(a1q), a1_study=a1(a1s), a2_summary=rd("a2/results/summary.csv"), a2_p95=rd([q for q in ("a2/results/p95_summary.csv", "a2_out_p95/summary.csv") if __import__("os").path.exists(q)][0]),
           a2_validate=rd("a2/results/validate_summary.csv"), admission=rd("a0_out/admission.csv"),
           a3=dict(n_events=rj["n_events"], summary=rj["temporal_summary"], loyo=rj["seeds"][0]["leave_one_year_out"] if isinstance(rj["seeds"], list) and isinstance(rj["seeds"][0], dict) and "leave_one_year_out" in rj["seeds"][0] else [], scenarios=rj["scenarios"], limits=rj["limits"], enabled=rj["coupling_enabled"]),
           manifest=[dict(name=m["name"], licence=m["licence"], status=m["status"], tier=m["tier"], feeds=m["feeds"], resolution=m.get("resolution", "")) for m in man])
json.dump(res, open(a.out, "w"), separators=(",", ":")); print("wrote", a.out, round(__import__("os").path.getsize(a.out) / 1e6, 2), "MB; trips", len(trips))
