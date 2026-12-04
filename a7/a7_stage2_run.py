"""Run stage 2 on preset routes for the A7 origin-destination pairs and report before/after on the full evaluator.
Usage: PYTHONPATH=. python a7/a7_stage2_run.py [pairs=6]"""
import sys, json, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import twin as TW, a7_stage2 as S2, a1_rsf as S
NP = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 6
T = TW.Twin("baseline"); pairs, _ = TW.pick_pairs(T, NP); PR = T.presets(); rows = []
for k, tr in enumerate(pairs):
    r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
    for name in ("Hand-set", "Learned (A1)", "Risk-averse"):
        x = PR[name]; p1 = T.route(x, s, t)
        if p1 is None: continue
        f1, i1 = T.evaluate_path(p1); p2, d = S2.refine(T, p1, x); f2, i2 = T.evaluate_path(p2)
        row = dict(pair=k, route=name, **{f"{a}_{b}": v for b, F, I in (("s1", f1, i1), ("s2", f2, i2)) for a, v in zip(TW.OBJ, F)},
                   **{f"{m}_{b}": I[m] for b, I in (("s1", i1), ("s2", i2)) for m in ("length_km", "development_m", "hairpins_needed", "min_radius_m", "tight_curve_km", "km_over_real_p90", "max_grade_pct")}, **d)
        rows.append(row); print(k, name, f"dev {i1['development_m']:.0f}->{i2['development_m']:.0f} m  Rmin {i1['min_radius_m']:.0f}->{i2['min_radius_m']:.0f}  cost {f1[0]:.2f}->{f2[0]:.2f}  len {i1['length_km']:.2f}->{i2['length_km']:.2f}", flush=True)
df = pd.DataFrame(rows); df.to_csv("a7/results/stage2.csv", index=False)
better = lambda c: float((df[c + "_s2"] < df[c + "_s1"]).mean())
summ = {"n": len(df), **{f"share_{c}_improved": better(c) for c in TW.OBJ if c != "neg_people_served"}, "median_dev_s1": float(df.development_m_s1.median()), "median_dev_s2": float(df.development_m_s2.median()),
        "median_rmin_s1": float(df.min_radius_m_s1.median()), "median_rmin_s2": float(df.min_radius_m_s2.median()), "median_cost_ratio": float((df.cost_s2 / df.cost_s1).median()), "median_len_ratio": float((df.length_km_s2 / df.length_km_s1).median())}
json.dump(summ, open("a7/results/stage2_summary.json", "w"), indent=1); print(summ)
