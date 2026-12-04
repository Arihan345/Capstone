"""A8 items 3+4 on the 12 pairs (4 quadrants x 3): runs the structure-aware cost (a8_cost) and the hairpin plan (a8_hairpin) on every route (8 router presets + the real road), and compares with the old relative cost.
Outputs a8/results/compare.csv, compare_summary.json. Questions: (1) does the planner beat the real road on the structure-aware cost? (2) does route order agree with the old cost (Spearman)? (3) how many hairpins does each route need, and how many does the real road already have?"""
import sys, json, pickle, numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a8_cost as AC, a8_hairpin as AH
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5); rows = []; cur = -1
for r in routes:
    if r["quad"] != cur: T.p = T.Ly.lsm = folds[f"lsm_q{r['quad']}"].astype("float32"); cur = r["quad"]
    f, info = T.evaluate_path(r["xy"]); c = AC.cost2(T.Ly, r["xy"], zs=zs); h = AH.plan(T.Ly, r["xy"], zs=zs, cost_per_km=c["cost_per_km"])
    h8 = AH.plan(T.Ly, r["xy"], p={**AH.HP, "g": 0.08}, zs=zs, cost_per_km=c["cost_per_km"]); h5 = AH.plan(T.Ly, r["xy"], p={**AH.HP, "g": 0.05}, zs=zs, cost_per_km=c["cost_per_km"])
    rows.append(dict(quad=r["quad"], pair=r["pair"], name=r["name"], old_cost=float(f[0]), landslide_risk=float(f[1]), length_km=c["length_km"], **{k: v for k, v in c.items() if k != "length_km"},
                     hp_n=h["n_hairpins"], hp_per_km=h["hairpins_per_km"], hp_added_km=h["added_km"], hp_cost=h["cost_total"], hp_series=h["n_series"], hp_spacing_fail=h["n_spacing_fail"], hp_feas_before=h["feas_before"], hp_feas_after=h["feas_after"],
                     hp_n_g8=h8["n_hairpins"], hp_per_km_g8=h8["hairpins_per_km"], hp_n_g5=h5["n_hairpins"], hp_per_km_g5=h5["hairpins_per_km"], cost_total_with_hp=c["cost_total"] + h["cost_total"], total_per_km_with_hp=(c["cost_total"] + h["cost_total"]) / max(c["length_km"], 1e-9)))
    if len(rows) % 12 == 0: print(len(rows), flush=True)
df = pd.DataFrame(rows); df.to_csv("a8/results/compare.csv", index=False); real = df[df.name == "Real road"].set_index(["quad", "pair"]); S = {}
for name in sorted(set(df.name) - {"Real road"}):
    x = df[df.name == name].set_index(["quad", "pair"]).join(real, rsuffix="_real")
    S[name] = dict(n=len(x), old_cost_ratio=float((x.old_cost / x.old_cost_real).median()), new_cost_ratio=float((x.cost_total / x.cost_total_real).median()), new_cost_with_hp_ratio=float((x.cost_total_with_hp / x.cost_total_with_hp_real).median()),
                   cheaper_old=float((x.old_cost < x.old_cost_real).mean()), cheaper_new=float((x.cost_total < x.cost_total_real).mean()), cheaper_new_hp=float((x.cost_total_with_hp < x.cost_total_with_hp_real).mean()),
                   hp_per_km=float(x.hp_per_km.median()), hp_per_km_real=float(x.hp_per_km_real.median()), len_ratio=float((x.length_km / x.length_km_real).median()), feas_after=float(x.hp_feas_after.median()))
sp = []
for (q, p), g in df.groupby(["quad", "pair"]):
    if len(g) >= 5: sp.append((spearmanr(g.old_cost, g.cost_total)[0], spearmanr(g.old_cost, g.cost_total_with_hp)[0]))
sp = np.array(sp); out = dict(by_route=S, spearman_old_vs_new_mean=float(np.nanmean(sp[:, 0])), spearman_old_vs_new_hp_mean=float(np.nanmean(sp[:, 1])),
    real_roads=dict(cut_m3_per_km=float(real.cut_m3_per_km.median()), wall_rm_per_km=float(real.wall_rm_per_km.median()), cd_per_km=float((real.n_cd / real.length_km).median()), cost_per_km_Rs_M=float(real.cost_per_km.median()), hp_per_km=float(real.hp_per_km.median()),
                    nh510_reference=dict(cut_m3_per_km=70290, wall_rm_per_km=909, cd_per_km=5.0, cost_per_km_Rs_M=117.5, source="NHIDCL DPR NH-510 Sikkim km16-32.5 (2017), widening of a 2-lane NH")),
    share_of_cost_real=dict(earthwork=float((real.cost_earthwork / real.cost_total).median()), walls=float((real.cost_walls / real.cost_total).median()), drainage=float((real.cost_drainage / real.cost_total).median()), pavement=float((real.cost_pavement / real.cost_total).median())))
json.dump(out, open("a8/results/compare_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
