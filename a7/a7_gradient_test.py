"""Fair test of the gradient-aware router vs real roads. Variants: g_des 0 (old), .06/.08/.10, smoothing 1 or 5.
Metrics per route: length ratio to the real road, valley dips (>=30 m prominence)/km, share of length steeper than 13%, corridor F1, and the six objectives.
Usage: PYTHONPATH=. python a7/a7_gradient_test.py [pairs_per_quadrant=3]"""
import sys, json, numpy as np, pandas as pd
from scipy.signal import find_peaks
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import twin as TW, a1_rsf as S
from src import fastroute as fr
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); PR = T.presets(); Z = T.Ly.raw
from scipy.ndimage import uniform_filter as _uf
Z = _uf(Z.astype('float32'), size=5)   # same smoothing for real and searched routes, so DSM noise doesn't inflate the real road's ascent
def prof(xy, step=30.0):
    xy = np.asarray(xy, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]; n = max(int(d[-1] // step), 2); s = np.linspace(0, d[-1], n)
    x = np.interp(s, d, xy[:, 0]); y = np.interp(s, d, xy[:, 1]); c, r = ~T.Ly.transform * (x, y); r = np.clip(r.astype(int), 0, Z.shape[0] - 1); c = np.clip(c.astype(int), 0, Z.shape[1] - 1)
    from scipy.ndimage import uniform_filter1d
    return s, uniform_filter1d(Z[r, c].astype(float), 3)
def geom(xy):
    s, z = prof(xy); km = s[-1] / 1000; w = 3; g = np.abs(z[w:] - z[:-w]) / (s[w:] - s[:-w] + 1e-9)
    dips = 0
    for sign in (1, -1):
        pk, _ = find_peaks(sign * z, prominence=30); dips += len(pk) if sign == -1 else 0
    return dict(km=km, dips_per_km=dips / max(km, 1e-6), steep13=float((g > 0.13).mean()), ascent=float(np.clip(np.diff(z), 0, None).sum()), descent=float(np.clip(-np.diff(z), 0, None).sum()))
VAR = [("cur", .08, 3, 0, .5, .4, 16.358), ("hg15", .08, 3, 0, .5, .15, 60), ("hg12", .08, 3, 0, .5, .12, 150), ("hg10", .08, 3, 0, .5, .10, 300), ("hg10gw1", .08, 3, 0, 1.0, .10, 300), ("hg08", .08, 3, 0, .5, .08, 600)]
rows = []
for q in range(4):
    T.p = T.Ly.lsm = folds[f"lsm_q{q}"].astype("float32"); trips = T.net.trips(N * 4, min_km=6, max_km=16, seed=21, quad=q, min_direct=0.3)
    sc = sorted(trips, key=lambda tr: -tr["km"] / max(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000, 1e-6))[:N]
    for k, tr in enumerate(sc):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
        fr_, ir = T.evaluate_path(tr["xy"]); base = dict(quad=q, pair=k); g = geom(tr["xy"])
        rows.append({**base, "variant": "real", "preset": "Real road", **g, "f1": 1.0, **dict(zip(TW.OBJ, fr_)), "development_m": ir["development_m"], "feas_ratio": ir["feas_ratio"], "shortfall_km": ir["shortfall_km"]})
        for vn, gd, sm, rf, gw, hg, hw in VAR:
            T.BASE["hard_grade"] = hg; T.BASE["hard_w"] = hw; T.GW = gw; T.BASE["rf"] = rf; T.BASE["g_des"] = gd; T.BASE["smooth"] = sm
            for name in ("Hand-set", "Learned (A1)"):
                p = T.route(PR[name], s, t)
                if p is None: continue
                f, i = T.evaluate_path(p); gg = geom(p); pr_, rc_, f1 = fr.f1_corridor(p, tr["xy"])
                rows.append({**base, "variant": vn, "preset": name, **gg, "f1": f1, **dict(zip(TW.OBJ, f)), "development_m": i["development_m"], "feas_ratio": i["feas_ratio"], "shortfall_km": i["shortfall_km"]})
        print(q, k, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("a7/results/gradient_test.csv", index=False)
real = df[df.variant == "real"].set_index(["quad", "pair"]); out = {}
out["real"] = {m: float(real[m].median()) for m in ("km", "dips_per_km", "steep13", "ascent", "descent", "feas_ratio", "shortfall_km")}
for vn, *_ in VAR:
    x = df[df.variant == vn].set_index(["quad", "pair", "preset"]).reset_index().set_index(["quad", "pair"]); j = x.join(real, rsuffix="_real")
    out[vn] = dict(n=len(j), len_ratio=float((j.km / j.km_real).median()), dips_per_km=float(j.dips_per_km.median()), steep13=float(j.steep13.median()), ascent_ratio=float((j.ascent / j.ascent_real).median()), f1=float(j.f1.median()), feas_ratio=float(j.feas_ratio.median()), feasible_share=float((j.feas_ratio>=1).mean()), shortfall_km=float(j.shortfall_km.median()),
                   cost_ratio=float((j.cost / j.cost_real).median()), risk_ratio=float((j.landslide_risk / j.landslide_risk_real).median()), beats_real_all=float(((j[TW.OBJ] <= j[[o + "_real" for o in TW.OBJ]].values).all(axis=1)).mean()))
json.dump(out, open("a7/results/gradient_test_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
