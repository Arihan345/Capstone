"""Data for the in-browser live router: study-area layers at 30 m (zlib-packed), learned A1 weights, A2 rates, and a study-area basemap.
Usage: PYTHONPATH=. python a4/a4_live_export.py [--rates data/raw/pwd_rates.json]  -> site/live_data.json"""
import sys, json, base64, zlib, argparse, numpy as np
sys.path[:0] = ["a1", "a2", "a3", "."]
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a2_lifecycle as L
from src import fastroute as fr
from pyproj import Transformer
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument("--rates", default=None); ap.add_argument("--out", default="site/live_data.json"); a = ap.parse_args()
RATES = {**L.RATES, **(json.load(open(a.rates)) if a.rates else {})}
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); net = RN.RoadNet("data/raw/osm_roads_tile.json"); H0, W0 = Ly.raw.shape
tf = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True); STUDY = (76.15, 32.05, 76.45, 32.35)
xa, ya = tf.transform([STUDY[0], STUDY[2]], [STUDY[1], STUDY[3]]); mg = 1500          # study box plus 3 km so a route can leave the box
c0 = max(int((xa[0] - mg - Ly.transform.c) / 30), 0); c1 = min(int((xa[1] + mg - Ly.transform.c) / 30) + 1, W0); r0 = max(int((Ly.transform.f - ya[1] - mg) / 30), 0); r1 = min(int((Ly.transform.f - ya[0] + mg) / 30) + 1, H0)
sl = (slice(r0, r1), slice(c0, c1)); h, w = r1 - r0, c1 - c0; print("grid", h, "x", w)
Ly.lsm = folds["lsm_q0"]                                                        # study area sits in quadrant 0: use the held-out map for it
# learned A1 weights: trained on the other three quadrants (no label from this quadrant), circularity-safe land cover, no hazard term
SAFE_LC = [k for k in S.LC_CODES if k not in (50, 60)]; M = S.fit_rsf(Ly, net.way_points([1, 2, 3]), SAFE_LC, False, seed=0)
QL = dict(haz=63, nstream=31, relief=31, ridge=15, valley=15)   # quantisation levels: smooth cost layers need few levels and compress far better
q8 = lambda x, s=255: np.clip(np.round(np.nan_to_num(x) * s), 0, 255).astype("uint8")
lc = Ly.lc[sl]; lci = np.full(lc.shape, 255, "uint8")
for i, k in enumerate(S.LC_CODES): lci[lc == k] = i
rsf_full = S.rsf_cell(Ly, M)                                                    # full-tile z-standardisation, as in the evaluation; export the cell cost's median for blending
layers = dict(elev=np.round(np.nan_to_num(Ly.raw[sl]) * 2).astype("<i2"), slope=np.clip(np.round(Ly.slope[sl] * 2), 0, 255).astype("uint8"), haz=q8(Ly.lsm[sl], QL["haz"]), nstream=q8(Ly.near_stream[sl], QL["nstream"]), relief=q8(Ly.relief[sl], QL["relief"]),
              ridge=q8(Ly.ridge[sl], QL["ridge"]), valley=q8(Ly.valley[sl], QL["valley"]), lc=lci, stream=np.packbits(Ly.stream[sl].astype(bool).ravel()))
cmin, cmax = float(Ly.constr.min()), float(Ly.constr.max()); sraw = np.exp(np.clip(Ly.slope, 0, 60) / 30.0); lo, hi = float(np.nanmin(sraw)), float(np.nanmax(sraw))
blob = {}; total = 0
for k, v in layers.items(): z = zlib.compress(np.ascontiguousarray(v).tobytes(), 9); blob[k] = base64.b64encode(z).decode(); total += len(z); print(k, len(z) // 1000, "KB")
print("layers total", total // 1000, "KB")
rs = rsf_full[sl]; params = dict(scales=dict(elev=2, slope=2, **QL), hand={**fr.DEFAULT}, base=dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079), life=L.lifecycle_router_params(RATES), rates=RATES,
    rsf=dict(coef=[float(x) for x in M["coef"]], mu=[float(x) for x in M["mu"]], sd=[float(x) for x in M["sd"]], lc_idx=[S.LC_CODES.index(k) for k in SAFE_LC], full_mean_std=None), constr_lo_hi=[lo, hi], pv=L.pv_factor(RATES["disc"], RATES["years"]), KM=L.KM,
    smooth=None)
z = rsf_full  # z-standardisation constants: cost = exp(-z_std); recompute z's mean/std over the whole tile so the browser reproduces them exactly
# z was standardised inside rsf_cell; recover mean/std of the raw score over the tile by re-running without standardisation
Hh, Ww = Ly.raw.shape; zraw = np.empty((Hh, Ww), "float32"); cols = np.arange(Ww)
for r in range(0, Hh, 200):
    rr = np.repeat(np.arange(r, min(r + 200, Hh)), Ww); cc = np.tile(cols, min(200, Hh - r)); zraw[r:r + 200] = (((S.feats(Ly, rr, cc, M["use_lc"], False) - M["mu"]) / M["sd"]) @ M["coef"]).reshape(-1, Ww)
params["rsf"]["full_mean_std"] = [float(zraw.mean()), float(zraw.std() + 1e-9)]
params["med_rsf"] = float(np.median(rsf_full)); params["med_life_static"] = float(np.median(L.lifecycle_cell(Ly.lsm, RATES)))
# ---- basemap over the whole grid ----
allways = json.load(open("data/raw/osm_roads_tile.json")); ctx = json.load(open("data/raw/osm_context.json"))
MAJ = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"}; MIN = {"tertiary", "unclassified", "residential", "tertiary_link"}
X0, X1 = Ly.transform.c + c0 * 30, Ly.transform.c + c1 * 30; Y1, Y0 = Ly.transform.f - r0 * 30, Ly.transform.f - r1 * 30
roads = []
for wy in allways:
    aa = np.array(wy["coords"]); x, y = tf.transform(aa[:, 0], aa[:, 1]); xy = np.c_[x, y]
    if xy[:, 0].max() < X0 or xy[:, 0].min() > X1 or xy[:, 1].max() < Y0 or xy[:, 1].min() > Y1: continue
    hw = wy["tags"].get("highway"); bb = xy[::2] if len(xy) > 4 else xy
    if len(xy) > 4 and (len(xy) - 1) % 2: bb = np.vstack([bb, xy[-1:]])
    roads.append([0 if hw in MAJ else 1 if hw in MIN else 2, np.round(bb).astype(int).ravel().tolist()])
inb = lambda x, y: X0 <= x <= X1 and Y0 <= y <= Y1
pl = [(p, *tf.transform(p["lon"], p["lat"])) for p in ctx["places"] if p.get("name") and p.get("place") in ("city", "town", "village")]
br = np.array(tf.transform(*np.array(ctx["bridges"]).T)).T if len(ctx["bridges"]) else np.zeros((0, 2)); cl = [(f, *tf.transform(f["lon"], f["lat"])) for f in ctx["facilities"] if f.get("kind") in ("hospital", "clinic") and f.get("lon") is not None]
z_ = np.nan_to_num(Ly.raw[sl].astype("float32")); dzdx = np.gradient(z_, axis=1) / 30; dzdn = -np.gradient(z_, axis=0) / 30; nrm = np.sqrt(dzdx ** 2 + dzdn ** 2 + 1); az, alt = np.radians(315), np.radians(45)
hs = np.clip((-dzdx * np.cos(alt) * np.sin(az) - dzdn * np.cos(alt) * np.cos(az) + np.sin(alt)) / nrm, 0, 1); lo_, hi_ = np.percentile(hs, [2, 98]); hs = np.clip((hs - lo_) / (hi_ - lo_ + 1e-6), 0, 1); hs2 = ndi.uniform_filter(hs, 2)[::2, ::2]
msk = Ly.stream[sl].astype(bool); lab, nl = ndi.label(msk, structure=np.ones((3, 3))); keep = np.bincount(lab.ravel()) >= 25; keep[0] = False; msk = keep[lab]
b64 = lambda arr: base64.b64encode(arr.astype("uint8").tobytes()).decode()
base = dict(hs_x0=float(X0), hs_y0=float(Y1), hs_h=int(hs2.shape[0]), hs_w=int(hs2.shape[1]), hs=b64(np.clip(hs2 * 255, 0, 255)), st_x0=float(X0), st_y0=float(Y1), st_h=int(msk.shape[0]), st_w=int(msk.shape[1]), st=base64.b64encode(np.packbits(msk.ravel()).tobytes()).decode(),
            roads=roads, places=[[round(x), round(y), p["name"], p["place"]] for p, x, y in pl if inb(x, y)][:60], bridges=[[round(x), round(y)] for x, y in br if inb(x, y)], clinics=[[round(x), round(y), f["kind"]] for f, x, y in cl if inb(x, y)])
out = dict(grid=dict(h=h, w=w, x0=float(X0), y0=float(Y1), res=30, c0=c0, r0=r0), layers=blob, params=params, base=base, study_box=[float(xa[0]), float(ya[0]), float(xa[1]), float(ya[1])])
json.dump(out, open(a.out, "w"), separators=(",", ":")); import os; print("wrote", a.out, round(os.path.getsize(a.out) / 1e6, 2), "MB")
