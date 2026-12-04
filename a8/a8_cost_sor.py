"""A8 item 5: re-price the cached A8 routes with Himachal PWD Schedule of Rates 2020 (SOR) instead of the NH-510 reference-class rates.
Source rates (SOR 2020, printed page numbers): formation by mechanical means 2.6.1 soil Rs131.05/m3, 2.7.1 ordinary rock Rs235.05, 2.7.2 hard rock (blasting) Rs426.55;
pavement per m2 of 5.5 m carriageway: subgrade 16.1 Rs91.30/m2, GSB 16.78.1 Rs2506.35/m3 (200 mm), WMM 16.79 Rs2627.15/m3 (250 mm), DBM 16.54.1 Rs10034.60/m3 (60 mm), BC 16.57.1 Rs10914.40/m3 (40 mm);
walls: random rubble masonry above plinth 7.2.1 Rs5843.55/m3 x ASSUMED 3.0 m3 per running metre; pipe culvert: NP2 RCC pipe 900 mm 19.6.10 Rs3882.55/m x ASSUMED 12 m + two masonry headwalls (ASSUMED 4 m3 each) + 20 m3 soil excavation.
Layer thicknesses, carriageway width, wall section and culvert geometry are ASSUMPTIONS, not SOR content. SOR rates are 2020 price level, not escalated. Pipe-only culvert is a LOWER BOUND (slab culverts / minor bridges are not priced)."""
import sys, json, pickle, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a8_cost as AC
pave = 5.5 * (91.30 + 0.20 * 2506.35 + 0.25 * 2627.15 + 0.06 * 10034.60 + 0.04 * 10914.40) * 1000   # Rs per km
wall = 3.0 * 5843.55
cd_pipe = 12 * 3882.55 + 2 * 4 * 5843.55 + 20 * 131.05
SETS = {"NH-510 (reference)": {},
        "SOR central (ordinary rock, pipe CD)": dict(rate_m3=235.05, rate_km=pave, rate_rm=wall, rate_cd=cd_pipe),
        "SOR soil (pipe CD)": dict(rate_m3=131.05, rate_km=pave, rate_rm=wall, rate_cd=cd_pipe),
        "SOR hard rock (NH-510 CD rate)": dict(rate_m3=426.55, rate_km=pave, rate_rm=wall, rate_cd=AC.P["rate_cd"])}
print(f"derived: pavement Rs {pave/1e6:.2f} M/km, wall Rs {wall:.0f}/Rm, pipe culvert Rs {cd_pipe:.0f} each")
T = TW.Twin("baseline"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5); rows = []
for r in routes:
    for k, R in SETS.items():
        c = AC.cost2(T.Ly, r["xy"], zs=zs, rates=R); rows.append(dict(quad=r["quad"], pair=r["pair"], name=r["name"], rates=k, **c))
df = pd.DataFrame(rows); df.to_csv("a8/results/cost_sor.csv", index=False); out = {"derived": dict(pavement_Rs_M_per_km=pave / 1e6, wall_Rs_per_Rm=wall, pipe_culvert_Rs=cd_pipe), "sets": {}}
for k in SETS:
    d = df[df.rates == k]; real = d[d.name == "Real road"].set_index(["quad", "pair"]); S = {}
    for n in sorted(set(d.name) - {"Real road"}):
        x = d[d.name == n].set_index(["quad", "pair"]).join(real, rsuffix="_real"); S[n] = dict(ratio_to_real=float((x.cost_total / x.cost_total_real).median()), cheaper_share=float((x.cost_total < x.cost_total_real).mean()))
    sh = {c: float((real[c] / real.cost_total).median()) for c in ("cost_earthwork", "cost_walls", "cost_drainage", "cost_pavement")}
    out["sets"][k] = dict(real_cost_per_km_Rs_M=float(real.cost_per_km.median()), real_share=sh, by_route=S)
    print(f"\n{k}: real road Rs {out['sets'][k]['real_cost_per_km_Rs_M']:.1f} M/km; shares " + ", ".join(f"{a[5:]} {b:.2f}" for a, b in sh.items()))
    for n, v in S.items(): print(f"   {n:24s} ratio {v['ratio_to_real']:.3f}  cheaper {v['cheaper_share']:.2f}")
json.dump(out, open("a8/results/cost_sor.json", "w"), indent=1)
