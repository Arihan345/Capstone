"""A9: cost of climate hardening for the 108 A8 routes (4 held-out quadrants x 3 pairs x [8 presets + real road]).
Hardening = (1) cross-drainage sized for a design rainfall uplift u (count x(1+u), the pipe-size effect folded into the count), (2) slope protection (1 Rm of breast wall per m of road) on every stretch whose hazard exceeds 0.5 on the extreme scenario (99th-percentile day).
ASSUMPTIONS, not data: u = 0.10 / 0.20 / 0.30 (Clausius-Clapeyron is about 7 percent per degree C), 1 Rm protection per m, rates from A8 (NH-510 class). Reported as a relative result."""
import sys, pickle, json, numpy as np, pandas as pd
sys.path[:0] = ['.', 'a1', 'a2', 'a3', 'a7', 'a8']
import twin as TW, a8_cost as AC
EXT = 3.08
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5)
rows = []; cur = -1
for r in routes:
    if r["quad"] != cur: T.Ly.lsm = folds[f"lsm_q{r['quad']}"].astype("float32"); cur = r["quad"]
    p = T.Ly.lsm; c = AC.cost2(T.Ly, r["xy"], zs=zs); km = c["length_km"]
    xy = np.asarray(r["xy"], float); seg = np.hypot(*np.diff(xy, axis=0).T); sd = np.r_[0, np.cumsum(seg)]; n = max(int(sd[-1] // 30), 2); t = np.linspace(0, sd[-1], n + 1)
    pts = np.c_[np.interp(t, sd, xy[:, 0]), np.interp(t, sd, xy[:, 1])]
    cols = np.clip(((pts[:, 0] - T.Ly.transform.c) / 30).astype(int), 0, p.shape[1] - 1); rws = np.clip(((T.Ly.transform.f - pts[:, 1]) / 30).astype(int), 0, p.shape[0] - 1)
    q0 = p[rws, cols].astype(float); lg = np.log(np.clip(q0, 1e-4, 1 - 1e-4) / (1 - np.clip(q0, 1e-4, 1 - 1e-4))); qx = 1 / (1 + np.exp(-(lg + EXT)))
    hz_t = float((q0 > 0.5).sum() * 30 / 1000); hz_x = float((qx > 0.5).sum() * 30 / 1000)
    row = dict(quad=r["quad"], pair=r["pair"], name=r["name"], length_km=km, base_cost=c["cost_total"], hz_typ_km=hz_t, hz_ext_km=hz_x)
    for u in (0.1, 0.2, 0.3):
        extra_cd = c["n_cd"] * u * AC.P["rate_cd"] / 1e6; extra_wall = hz_x * 1000 * AC.P["rate_rm"] / 1e6
        row[f"harden_cost_u{int(u*100)}"] = extra_cd + extra_wall; row[f"harden_pct_u{int(u*100)}"] = 100 * (extra_cd + extra_wall) / c["cost_total"]
    row["wall_part_u20"] = hz_x * 1000 * AC.P["rate_rm"] / 1e6; rows.append(row)
df = pd.DataFrame(rows); df.to_csv("a9/adapt.csv", index=False)
real = df[df.name == "Real road"]; srch = df[df.name != "Real road"]
out = {"n_routes": len(df), "real": real[["base_cost", "hz_ext_km", "harden_pct_u20", "harden_pct_u10", "harden_pct_u30"]].mean().to_dict(), "searched": srch[["base_cost", "hz_ext_km", "harden_pct_u20", "harden_pct_u10", "harden_pct_u30"]].mean().to_dict(),
       "by_name": df.groupby("name")[["hz_ext_km", "harden_pct_u20", "harden_cost_u20", "base_cost"]].mean().round(2).to_dict("index")}
# paired: same pair, preset minus real
pv = df.pivot_table(index=["quad", "pair"], columns="name", values="harden_cost_u20"); out["paired_ratio_to_real_u20"] = {k: float((pv[k] / pv["Real road"]).mean()) for k in pv.columns if k != "Real road"}
json.dump(out, open("a9/adapt_summary.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("real", "searched")}, indent=1)); print(json.dumps(out["paired_ratio_to_real_u20"], indent=1))
