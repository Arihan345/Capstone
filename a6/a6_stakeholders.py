"""A6: stakeholder views on the Pareto front. Each stakeholder states importance levels (1-5) for the four objectives (cost, risk, environment, access); levels become a Saaty
pairwise matrix and AHP weights (src/mcda.py, consistency ratio reported). For each origin-destination pair the stakeholder's pick is the non-dominated route that minimises the
weighted sum of min-max normalised objectives over that pair's front. The levels below are PLACEHOLDER judgments by the author, to be replaced by real stakeholder input.
Reports: each stakeholder's pick, how many different routes the five picks amount to, and each stakeholder's regret (loss on their own score when given another stakeholder's pick).
Usage: PYTHONPATH=. python a6/a6_stakeholders.py [--smoke]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ".")
from src import mcda
smoke = "--smoke" in sys.argv; tag = "_smoke" if smoke else ""
OBJ = ["cost", "risk", "env", "neg_pop_served"]
LEVELS = {"Planner": [4, 4, 3, 3], "PWD engineer": [5, 4, 2, 2], "Disaster management": [2, 5, 2, 3], "Environment department": [2, 3, 5, 2], "Local community": [2, 3, 2, 5]}
def matrix(l): return np.array([[mcda._saaty(a / b) for b in l] for a in l], float)
W = {k: mcda.ahp_weights(matrix(v)) for k, v in LEVELS.items()}; CR = {k: mcda.consistency_ratio(matrix(v)) for k, v in LEVELS.items()}
D = pd.read_csv(f"a6/results/moo_solutions{tag}.csv"); rows = []; regret = []
for pair, g in D.groupby("pair"):
    F = g[g.kind == "front"].reset_index(drop=True); X = F[OBJ].to_numpy(); N = (X - X.min(0)) / np.where(np.ptp(X, 0) == 0, 1, np.ptp(X, 0)); picks = {}
    for s, w in W.items():
        sc = N @ w; i = int(np.argmin(sc)); picks[s] = i; rows.append(dict(pair=pair, stakeholder=s, front_size=len(F), row=i, **{o: F.loc[i, o] for o in OBJ}, length_km=F.loc[i, "length_km"], prot_km=F.loc[i, "prot_km"], served=F.loc[i, "served"]))
    for s, w in W.items():
        own = (N[picks[s]] @ w)
        for s2 in W:
            if s2 != s: regret.append(dict(pair=pair, holder=s, forced_pick_of=s2, regret=float(N[picks[s2]] @ w - own)))
    rows[-1]["distinct_picks_in_pair"] = len(set(picks.values()))
P = pd.DataFrame(rows); P.to_csv(f"a6/results/stakeholder_picks{tag}.csv", index=False)
Rg = pd.DataFrame(regret); Rg.to_csv(f"a6/results/stakeholder_regret{tag}.csv", index=False)
print("AHP weights (cost, risk, env, access) and consistency ratio (< 0.10 acceptable):")
for k in W: print(f"  {k:24s}", W[k].round(3), "CR", round(CR[k], 3))
print("\nmean objective values of each stakeholder's pick over pairs:\n", P.groupby("stakeholder")[OBJ + ["length_km", "prot_km", "served"]].mean().round(2).to_string())
print("\ndistinct routes among the five picks, per pair:", P.groupby("pair").distinct_picks_in_pair.max().tolist())
print("\nmean regret when forced to take another stakeholder's pick (0 = same, 1 = worst end of the front):\n", Rg.groupby("holder").regret.mean().round(3).to_string())
json.dump(dict(levels=LEVELS, weights={k: v.round(4).tolist() for k, v in W.items()}, consistency_ratio={k: round(float(v), 4) for k, v in CR.items()}, note="levels are placeholder judgments by the author"), open(f"a6/results/stakeholder_weights{tag}.json", "w"), indent=1)
