"""A1 extras: (1) audit of the OpenStreetMap road labels, (2) road-preference model trained on audited labels, (3) neural (MLP) preference model.
All evaluated like run_a1.py (held-out quadrant, corridor F1 at 150 m) with the gradient-aware router.
Usage: PYTHONPATH=.:a1 python a1/a1_extra.py [trips_per_quadrant=40]"""
import json, sys, time, numpy as np, pandas as pd
from scipy import ndimage as ndi
from src import fastroute as fr
import a1_roadnet as RN, a1_router as R, a1_rsf as S
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
Ly = S.load_layers(); net = RN.RoadNet("data/raw/osm_roads_tile.json"); Zs = ndi.uniform_filter(Ly.raw.astype("float32"), size=5)
base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.10, hard_w=300.0, earth_w=1.324, cross_pen=5.079, smooth=3, g_des=0.08)
# ---------- 1. audit ----------
rows = []
for i, w in enumerate(net.ways):
    m = net.wid == i; xy = net.xy_all[m]
    if len(xy) < 2: continue
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]; n = max(int(d[-1] // 30), 1); s = np.linspace(0, d[-1], n + 1)
    x = np.interp(s, d, xy[:, 0]); y = np.interp(s, d, xy[:, 1]); r, c = S.xy_to_rc(Ly, np.c_[x, y]); ok = (((Ly.transform.f - y) / 30).astype(int) >= 0)
    rr = np.clip(((Ly.transform.f - y) / 30).astype(int), 0, Ly.raw.shape[0] - 1); cc = np.clip(((x - Ly.transform.c) / 30).astype(int), 0, Ly.raw.shape[1] - 1)
    z = Zs[rr, cc]; g = np.abs(np.diff(z)) / 30.0 if len(z) > 1 else np.array([0.0])
    t = w["tags"]; rows.append(dict(i=i, hw=t.get("highway"), surface=t.get("surface", ""), km=d[-1] / 1000, g50=float(np.median(g)), g90=float(np.percentile(g, 90)), unpaved=t.get("surface", "") in ("unpaved", "ground", "dirt", "gravel", "compacted", "earth", "grass", "sand", "mud")))
A = pd.DataFrame(rows); A["flag_grade"] = A.g90 > 0.25; A["flag_short"] = A.km < 0.06; A["flag"] = A.flag_grade | A.flag_short | A.unpaved
summ = A.groupby("hw").agg(ways=("i", "count"), km=("km", "sum"), grade_p50=("g50", "median"), grade_p90=("g90", "median"), share_unpaved=("unpaved", "mean"), share_steep_g90_over_25=("flag_grade", "mean"), share_flagged=("flag", "mean")).round(3)
summ.loc["ALL"] = [len(A), A.km.sum(), A.g50.median(), A.g90.median(), A.unpaved.mean(), A.flag_grade.mean(), A.flag.mean()]; summ = summ.round(3)
summ.to_csv("a1/results/osm_audit_by_class.csv"); print(summ.to_string()); keep_ways = set(A.i[~A.flag])
log(f"audit: {len(A)} ways, {A.km.sum():.0f} km; flagged {A.flag.mean():.1%} of ways ({A[A.flag].km.sum() / A.km.sum():.1%} of length); kept {len(keep_ways)}")
def way_points_of(ids, quads, step=30.0):
    res = []
    for i in ids:
        m = net.wid == i; ll = net.lonlat_all[m]; xy = net.xy_all[m]
        if not np.isin(RN.quadrant(ll[:, 0], ll[:, 1]), quads).all(): continue
        for a, b in zip(xy[:-1], xy[1:]):
            k = max(int(np.hypot(*(b - a)) // step), 1); res.append(a + (b - a) * (np.arange(k)[:, None] / k))
    return np.vstack(res) if res else np.zeros((0, 2))
# ---------- 2/3. evaluation ----------
out = []
for q in range(4):
    test = net.trips(N, seed=q, quad=q, min_km=6); tr_q = [k for k in range(4) if k != q]
    all_xy = way_points_of(range(len(net.ways)), tr_q); aud_xy = way_points_of(sorted(keep_ways), tr_q)
    models = {"RSF + land cover": S.rsf_cell(Ly, S.fit_rsf(Ly, all_xy, True)), "RSF + land cover, audited labels": S.rsf_cell(Ly, S.fit_rsf(Ly, aud_xy, True)),
              "Neural RSF + land cover": S.nrsf_cell(Ly, S.fit_nrsf(Ly, all_xy, True)), "Neural RSF + land cover, audited labels": S.nrsf_cell(Ly, S.fit_nrsf(Ly, aud_xy, True))}
    log(f"quadrant {q}: {len(test)} trips, {len(all_xy)} / {len(aud_xy)} training points (all / audited)")
    for i, tr in enumerate(test):
        r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
        if not (len(r0) and len(r1)): continue
        for name, cell in models.items():
            path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), base, margin=60)
            if path is None: continue
            pxy = np.array([Ly.xy(a, b) for a, b in path]); _, _, f = fr.f1_corridor(pxy, tr["xy"], 150); out.append(dict(quad=q, trip=i, method=name, f150=f))
df = pd.DataFrame(out); df.to_csv("a1/results/a1_extra_trips.csv", index=False)
print(df.groupby("method").f150.agg(["mean", "std", "count"]).round(3).to_string())
piv = df.pivot_table(index=["quad", "trip"], columns="method", values="f150"); res = []
for m in piv.columns:
    if m == "RSF + land cover": continue
    d = (piv[m] - piv["RSF + land cover"]).dropna().values; bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
    res.append(dict(method=m, gain_vs_linear_rsf=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n=len(d), win_rate=(d > 0).mean()))
R_ = pd.DataFrame(res).round(3); R_.to_csv("a1/results/a1_extra_paired.csv", index=False); print(R_.to_string())
print(df.groupby(["quad", "method"]).f150.mean().unstack().round(3).to_string()); log("done")
