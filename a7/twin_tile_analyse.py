"""A7 on new tiles, summary: per tile (and the home study area for comparison), what the integrated twin returns and how much the weights decide.
Per pair: front size, presets and real road dominated, best front route against the real road on cost and landslide risk, and weight-space robustness over six objectives
(5,000 weight vectors from Dirichlet(1,...,1): share of weight space won by the top route; equal-weights, CRITIC and knee picks; the five placeholder stakeholder picks).
Usage: PYTHONPATH=. python a7/twin_tile_analyse.py   (writes a7/results/twin_tiles_summary.csv, twin_tiles_pairs.csv, twin_tiles_summary.json)"""
import json, numpy as np, pandas as pd
from src import mcda
FILES = {"N32E076 (home)": "a7/results/twin_report.json", "N32E077": "a7/results/twin_report_N32E077.json", "N31E078": "a7/results/twin_report_N31E078.json", "N32E078": "a7/results/twin_report_N32E078.json"}
rng = np.random.default_rng(7); Wd = rng.dirichlet(np.ones(6), 5000); rows = []
for tile, f in FILES.items():
    d = json.load(open(f)); OBJ = d["objectives"]; SW = {k: np.array(v) for k, v in d["stakeholder_weights"].items()}
    for p in d["pairs"]:
        F = np.array([[fr["f"][o] for o in OBJ] for fr in p["front"]]); N = (F - F.min(0)) / np.where(np.ptp(F, 0) == 0, 1, np.ptp(F, 0)); real = np.array([p["real"]["f"][o] for o in OBJ])
        C = np.corrcoef(N.T); C = np.nan_to_num(C); crit = N.std(0) * (1 - C).sum(1); crit = crit / crit.sum() if crit.sum() > 0 else np.full(6, 1 / 6)
        win = np.argmin(N @ Wd.T, axis=0); share = np.bincount(win, minlength=len(F)) / len(Wd); top = int(np.argmax(share)); sk = {k: int(np.argmin(N @ w)) for k, w in SW.items()}
        eq = int(np.argmin(N @ np.full(6, 1 / 6))); cr = int(np.argmin(N @ crit)); knee = int(np.argmin(np.linalg.norm(N, axis=1))); ci = OBJ.index("cost"); ri = OBJ.index("landslide_risk")
        best_c = F[:, ci].min(); lenreal = p["real"]["info"]["length_km"]
        rows.append(dict(tile=tile, pair=p["pair"], real_km=round(p["real"]["km"], 1), front=len(F), presets_dominated=sum(p["preset_dominated"].values()), presets=len(p["preset_dominated"]),
                         real_dominated=bool(any((F[i] <= real).all() and (F[i] < real).any() for i in range(len(F)))), min_cost_ratio_to_real=best_c / real[ci], min_risk_ratio_to_real=F[:, ri].min() / max(real[ri], 1e-9),
                         top_share=float(share[top]), routes_gt5pct=int((share > .05).sum()), equal_is_top=eq == top, knee_is_top=knee == top, critic_is_top=cr == top, placeholder_distinct=len(set(sk.values())),
                         placeholder_share_of_weight_space=float(share[sorted(set(sk.values()))].sum()), pick_cost_ratio=F[sk["Planner"], ci] / real[ci], pick_risk_ratio=F[sk["Planner"], ri] / max(real[ri], 1e-9)))
P = pd.DataFrame(rows); P.to_csv("a7/results/twin_tiles_pairs.csv", index=False)
S = P.groupby("tile", sort=False).agg(pairs=("pair", "count"), front=("front", "mean"), presets_dominated_share=("presets_dominated", "sum"), presets_total=("presets", "sum"), real_dominated=("real_dominated", "sum"),
    min_cost_ratio=("min_cost_ratio_to_real", "median"), min_risk_ratio=("min_risk_ratio_to_real", "median"), top_share=("top_share", "mean"), routes_gt5pct=("routes_gt5pct", "mean"), equal_is_top=("equal_is_top", "sum"), knee_is_top=("knee_is_top", "sum"),
    critic_is_top=("critic_is_top", "sum"), placeholder_distinct=("placeholder_distinct", "mean"), planner_cost_ratio=("pick_cost_ratio", "median"), planner_risk_ratio=("pick_risk_ratio", "median")).round(3)
S["presets_dominated_share"] = (S.presets_dominated_share / S.presets_total).round(3); S = S.drop(columns="presets_total"); S.to_csv("a7/results/twin_tiles_summary.csv"); print(S.T.to_string()); print(P.round(2).to_string())
json.dump(json.loads(S.reset_index().to_json(orient="records")), open("a7/results/twin_tiles_summary.json", "w"), indent=1)
