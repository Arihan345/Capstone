"""A8 item 7: re-price the cached A8 routes with the HP PWD PMGSY Schedule of Rates 2021 (road + bridge volumes) and an SP:72-2015 pavement.
Rates (PMGSY road SOR 2021, through rates, Rs): hill-road excavation soil (mech) 125.53/m3, ordinary rock 182, hard rock 356 (item 37);
wall (item 38): stone masonry 1:5 4891/m3, PCC M10 5565/m3, excavation 371/m3, filter 1554/m3, backfill 1050/m3; pipe NP2 900 mm 3341/m (item 41);
pavement per m2 (SP:72-2015 Fig. 4, subgrade CBR 5-6, T6 3-6 lakh ESAL = 20 mm premix carpet + 75 mm WBM Gr3 + 75 mm WBM base + 125 mm GSB + 100 mm improved subgrade):
premix carpet VG-10 165 + seal coat Type B 58 + prime coat 55 + WBM Gr3 (mech) 2278/m3 x 0.150 + GSB Gr II 1664/m3 x 0.125 + subgrade 310/m3 x 0.100 -> Rs/m2, x 5.5 m width (kept equal to a8_cost_sor).
Slab culvert: bridge SOR 2021 RCC M25 7662/m3, RR masonry 5187/m3, PCC M15 6200/m3; steel 76.85/kg and shuttering 468.30/m2 are still HP PWD SOR 2020. Wall/culvert dimensions are ASSUMED (unchanged from a8_cost_sor). No escalation."""
import sys, json, pickle, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a8_cost as AC
m2 = 165 + 58 + 55 + 2278 * .150 + 1664 * .125 + 310 * .100
pave = 5.5 * m2 * 1000
pave_heavy = 5.5 * (91.30 + 0.20 * 2506.35 + 0.25 * 2627.15 + 0.06 * 10034.60 + 0.04 * 10914.40) * 1000
wall = 3.0 * 4891 + 0.5 * 5565 + 1.5 * 371 + 0.6 * 1554 + 1.0 * 1050
cd_pipe = 12 * 3341 + 2 * 4 * 4891 + 20 * 371
deck = 4.8 * 8.5 * 0.40
cd_slab = deck * 7662 + deck * 120 * 76.85 + 4.8 * 8.5 * 468.30 + (2 * 2.5 * 1.0 * 8.5 + 4 * 8) * 5187 + 8 * 6200 + 60 * 182

# HP PMGSY SoR 2025 (Final_Standard_SoR_File_03.2025, "Proposed SoR (Rates 2025)"): only items identified one-to-one are replaced; every other item stays at the 2021 rate.
# hill-road excavation mech: soil 179.78, ordinary rock 310.33, hard rock 471.74; GSB Gr II 2147.12/m3; premix carpet 20 mm (emulsion) 197.02/m2; prime coat 55.29/m2.
m2_25 = 197.02 + 58 + 55.29 + 2278 * .150 + 2147.12 * .125 + 310 * .100
pave25 = 5.5 * m2_25 * 1000
SETS = {"NH-510 (reference)": {},
        "PMGSY central (ord. rock, pipe CD, SP:72 pavement)": dict(rate_m3=182., rate_km=pave, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY soil": dict(rate_m3=125.53, rate_km=pave, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY hard rock": dict(rate_m3=356., rate_km=pave, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY central + slab CD": dict(rate_m3=182., rate_km=pave, rate_rm=wall, rate_cd=cd_slab),
        "PMGSY central, heavy NH-type pavement": dict(rate_m3=182., rate_km=pave_heavy, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY central, pavement +20%": dict(rate_m3=182., rate_km=pave * 1.2, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY 2025-proposed items (ord. rock)": dict(rate_m3=310.33, rate_km=pave25, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY 2025-proposed items (soil)": dict(rate_m3=179.78, rate_km=pave25, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY 2025-proposed items (hard rock)": dict(rate_m3=471.74, rate_km=pave25, rate_rm=wall, rate_cd=cd_pipe),
        "PMGSY central, pavement -20%": dict(rate_m3=182., rate_km=pave * .8, rate_rm=wall, rate_cd=cd_pipe)}
print(f"2025 pavement Rs {pave25/1e6:.2f} M/km"); print(f"derived: pavement Rs {pave/1e6:.2f} M/km ({m2:.0f}/m2) vs heavy {pave_heavy/1e6:.2f}; wall Rs {wall:.0f}/Rm; pipe CD Rs {cd_pipe:.0f}; slab CD Rs {cd_slab:.0f}")
T = TW.Twin("baseline"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5); rows = []
for r in routes:
    for k, R in SETS.items():
        c = AC.cost2(T.Ly, r["xy"], zs=zs, rates=R); rows.append(dict(quad=r["quad"], pair=r["pair"], name=r["name"], rates=k, **c))
df = pd.DataFrame(rows); df.to_csv("a8/results/cost_pmgsy.csv", index=False); out = {"derived": dict(pavement_Rs_M_per_km=pave / 1e6, wall_Rs_per_Rm=wall, pipe_culvert_Rs=cd_pipe, slab_culvert_Rs=cd_slab), "sets": {}}
for k in SETS:
    d = df[df.rates == k]; real = d[d.name == "Real road"].set_index(["quad", "pair"]); S = {}
    for n in sorted(set(d.name) - {"Real road"}):
        x = d[d.name == n].set_index(["quad", "pair"]).join(real, rsuffix="_real"); S[n] = dict(ratio_to_real=float((x.cost_total / x.cost_total_real).median()), cheaper_share=float((x.cost_total < x.cost_total_real).mean()))
    sh = {c: float((real[c] / real.cost_total).median()) for c in ("cost_earthwork", "cost_walls", "cost_drainage", "cost_pavement")}
    out["sets"][k] = dict(real_cost_per_km_Rs_M=float(real.cost_per_km.median()), real_share=sh, by_route=S)
    print(f"\n{k}: real road Rs {out['sets'][k]['real_cost_per_km_Rs_M']:.1f} M/km; shares " + ", ".join(f"{a[5:]} {b:.2f}" for a, b in sh.items()))
    for n, v in S.items(): print(f"   {n:24s} ratio {v['ratio_to_real']:.3f}  cheaper {v['cheaper_share']:.2f}")
json.dump(out, open("a8/results/cost_pmgsy.json", "w"), indent=1)
