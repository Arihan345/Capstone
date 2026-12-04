"""A8 item 2a: confidence intervals for the headline routing results.
Input a7/results/gradient_test.csv (24 pairs x 2 presets per variant, 12 real roads... each pair is one real road and its searched routes).
Cluster bootstrap over pairs (the two presets on one pair share a real road, so they are not independent). 5000 resamples, percentile 95% intervals.
Compares the adopted variant (hg10: g_des 8%, hard grade 10%, gully weight 0.5) with the earlier one ('cur': soft limit only). Output a8/results/ci.json and ci.md."""
import json, numpy as np, pandas as pd
d = pd.read_csv("a7/results/gradient_test.csv"); real = d[d.variant == "real"].set_index(["quad", "pair"]); rng = np.random.default_rng(0)
def table(v):
    x = d[d.variant == v].set_index(["quad", "pair"]).join(real, rsuffix="_real", how="inner").reset_index()
    x["len_ratio"] = x.km / x.km_real; x["cost_ratio"] = x.cost / x.cost_real; x["risk_ratio"] = x.landslide_risk / x.landslide_risk_real; x["feasible"] = (x.feas_ratio >= 1.0).astype(float); return x
def boot(x, col, fn=np.median, B=5000):
    pairs = x[["quad", "pair"]].drop_duplicates().values.tolist(); idx = {tuple(p): x.index[(x.quad == p[0]) & (x.pair == p[1])].values for p in pairs}; vals = []
    for _ in range(B):
        pick = rng.integers(0, len(pairs), len(pairs)); rows = np.concatenate([idx[tuple(pairs[i])] for i in pick]); vals.append(fn(x.loc[rows, col].values))
    return float(fn(x[col].values)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
M = [("len_ratio", "Length ratio to real road (median)", np.median), ("dips_per_km", "Valley dips per km (median)", np.median), ("steep13", "Share of length above 13% (median)", np.median), ("f1", "Corridor F1 vs real road (median)", np.median),
     ("feasible", "Feasible share (feasibility ratio >= 1)", np.mean), ("cost_ratio", "Cost ratio to real road (median)", np.median), ("risk_ratio", "Landslide-risk ratio to real road (median)", np.median)]
out = {}; md = ["| Metric | Earlier (soft limit) | Adopted (g 8%, hard 10%, gully 0.5) | Real roads |", "|---|---|---|---|"]
for col, label, fn in M:
    a = boot(table("cur"), col, fn); b = boot(table("hg10"), col, fn); out[col] = dict(label=label, earlier=a, adopted=b)
    rr = {"dips_per_km": real.dips_per_km.median(), "steep13": real.steep13.median()}.get(col); f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    md.append(f"| {label} | {f(a)} | {f(b)} | {'' if rr is None else f'{rr:.2f}'} |")
# paired difference adopted - earlier on the same pair and preset
x = table("hg10").set_index(["quad", "pair", "preset"]); y = table("cur").set_index(["quad", "pair", "preset"]); dd = {}
for col in ("len_ratio", "steep13", "f1", "dips_per_km", "risk_ratio"):
    diff = (x[col] - y[col]).dropna(); dfm = diff.reset_index(); dfm["v"] = diff.values; pairs = dfm[["quad", "pair"]].drop_duplicates().values.tolist(); vals = []
    for _ in range(5000):
        pk = rng.integers(0, len(pairs), len(pairs)); vals.append(np.median(np.concatenate([dfm.v[(dfm.quad == pairs[i][0]) & (dfm.pair == pairs[i][1])].values for i in pk])))
    dd[col] = dict(median_diff=float(np.median(diff)), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))
out["paired_difference_adopted_minus_earlier"] = dd; json.dump(out, open("a8/results/ci.json", "w"), indent=1)
md += ["", "Paired difference (adopted minus earlier), median over pair x preset with cluster-bootstrap 95% interval:", ""] + [f"- {k}: {v['median_diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in dd.items()]
open("a8/results/ci.md", "w").write("\n".join(md)); print("\n".join(md))
