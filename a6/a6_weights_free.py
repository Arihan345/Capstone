"""A6b: expert-free ways to choose on the Pareto front (no stakeholder survey available).
(1) Equal weights. (2) CRITIC objective weights computed from each pair's front (contrast x (1 - correlation)); reported per pair. (3) Knee point: front route nearest to the ideal point in min-max space.
(4) Weight-space robustness: 5,000 weight vectors drawn uniformly from the 4-simplex (Dirichlet(1,1,1,1)); for each pair, the share of weight space won by each front route. A route that wins a large share
is a defensible recommendation whatever the stakeholders say; a pair where many routes each win a small share is a pair where the weights decide. (5) The five PLACEHOLDER stakeholder picks from a6_stakeholders.py, for comparison.
Usage: PYTHONPATH=. python a6/a6_weights_free.py"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "."); from src import mcda
OBJ = ["cost", "risk", "env", "neg_pop_served"]
D = pd.read_csv("a6/results/moo_solutions.csv"); rng = np.random.default_rng(7); Wd = rng.dirichlet(np.ones(4), 5000)
LEV = {"Planner": [4, 4, 3, 3], "PWD engineer": [5, 4, 2, 2], "Disaster management": [2, 5, 2, 3], "Environment department": [2, 3, 5, 2], "Local community": [2, 3, 2, 5]}
SW = {k: mcda.ahp_weights(np.array([[mcda._saaty(a / b) for b in v] for a in v], float)) for k, v in LEV.items()}
rows = []; crit_all = []
for pair, g in D.groupby("pair"):
    F = g[g.kind == "front"].reset_index(drop=True); X = F[OBJ].to_numpy(); N = (X - X.min(0)) / np.where(np.ptp(X, 0) == 0, 1, np.ptp(X, 0))
    C = np.corrcoef(N.T); sd = N.std(0); crit = sd * (1 - C).sum(1); crit = crit / crit.sum(); crit_all.append(crit)
    eq = int(np.argmin(N @ np.full(4, .25))); cr = int(np.argmin(N @ crit)); knee = int(np.argmin(np.linalg.norm(N, axis=1)))
    win = np.argmin(N @ Wd.T, axis=0); share = np.bincount(win, minlength=len(F)) / len(Wd); top = np.argsort(-share)
    sk = {k: int(np.argmin(N @ w)) for k, w in SW.items()}; covered = float(share[sorted(set(sk.values()))].sum())
    rows.append(dict(pair=pair, front=len(F), routes_winning_gt5pct=int((share > .05).sum()), top_route=int(top[0]), top_share=float(share[top[0]]), top2_share=float(share[top[:2]].sum()),
                     equal=eq, critic=cr, knee=knee, equal_is_top=bool(eq == top[0]), knee_is_top=bool(knee == top[0]), critic_is_top=bool(cr == top[0]), placeholder_picks_distinct=len(set(sk.values())), placeholder_pick_share_of_weight_space=covered,
                     top_len_km=float(F.loc[top[0], "length_km"]), top_cost=float(F.loc[top[0], "cost"]), top_risk=float(F.loc[top[0], "risk"])))
R = pd.DataFrame(rows); R.to_csv("a6/results/weights_free.csv", index=False); crit = np.mean(crit_all, 0)
print("CRITIC weights (cost, risk, env, access), mean over pairs:", crit.round(3), " per pair min/max:", np.min(crit_all, 0).round(2), np.max(crit_all, 0).round(2))
print(R.round(3).to_string())
print("\nmean share of weight space won by the top route: %.2f; by the top two: %.2f" % (R.top_share.mean(), R.top2_share.mean()))
print("pairs where equal-weights pick = most-robust route: %d/%d; knee: %d/%d; CRITIC: %d/%d" % (R.equal_is_top.sum(), len(R), R.knee_is_top.sum(), len(R), R.critic_is_top.sum(), len(R)))
json.dump(dict(critic_mean=crit.round(4).tolist(), mean_top_share=float(R.top_share.mean()), mean_top2_share=float(R.top2_share.mean())), open("a6/results/weights_free.json", "w"), indent=1)
