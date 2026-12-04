"""Routing sensitivity to the hazard map: same 12 pairs x 8 router presets as a8_routes_cache.py, routed once on the inventory-only held-out hazard map (routes.pkl) and once on the union-catalogue map (tile_lsm_folds_union.npz).
Per route: length, mean and p90 hazard under BOTH maps, overlap with the inventory-only route (Jaccard of cells within 1 cell), structure-aware cost (SOR central rates, a8_cost_sor). Question: do route choices or the 'no route is clearly less hazardous than the real road' finding change?
Output a8/results/union_routes.csv, union_routes.json."""
import sys, json, pickle, numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a1_rsf as S, a8_cost as AC
pave = 5.5 * (91.30 + 0.20 * 2506.35 + 0.25 * 2627.15 + 0.06 * 10034.60 + 0.04 * 10914.40) * 1000; wall = 3.0 * 5843.55
deck = 4.8 * 8.5 * 0.40; cd_slab = deck * 7835.75 + deck * 120 * 76.85 + 4.8 * 8.5 * 468.30 + (2 * 2.5 * 1.0 * 8.5 + 4 * 8) * 5843.55 + 8 * 5424.85 + 60 * 235.05
SOR = dict(rate_m3=235.05, rate_km=pave, rate_rm=wall, rate_cd=cd_slab)
T = TW.Twin("baseline"); fa = np.load("models/tile_lsm_folds.npz"); fb = np.load("models/tile_lsm_folds_union.npz"); PR = T.presets(); base = pickle.load(open("a8/results/routes.pkl", "rb"))
zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5); rows = []
def cells(xy):
    r, c = S.xy_to_rc(T.Ly, np.asarray(xy)); return r, c
def mask(xy):
    r, c = cells(xy); m = np.zeros(T.Ly.raw.shape, bool); m[np.clip(r, 0, m.shape[0] - 1), np.clip(c, 0, m.shape[1] - 1)] = True; return ndi.binary_dilation(m, iterations=1)
def haz(xy, L):
    r, c = cells(xy); v = L[np.clip(r, 0, L.shape[0] - 1), np.clip(c, 0, L.shape[1] - 1)]; return float(v.mean()), float(np.percentile(v, 90))
for q in range(4):
    La, Lb = fa[f"lsm_q{q}"].astype("float32"), fb[f"lsm_q{q}"].astype("float32"); T.p = T.Ly.lsm = Lb
    pairs = sorted(set(r["pair"] for r in base if r["quad"] == q))
    for k in pairs:
        real = next(r for r in base if r["quad"] == q and r["pair"] == k and r["name"] == "Real road"); s_, t_ = S.xy_to_rc(T.Ly, real["xy"][:1]), S.xy_to_rc(T.Ly, real["xy"][-1:]); s, t = (int(s_[0][0]), int(s_[1][0])), (int(t_[0][0]), int(t_[1][0]))
        items = [("Real road", real["xy"], real["xy"])] + [(r["name"], r["xy"], None) for r in base if r["quad"] == q and r["pair"] == k and r["name"] != "Real road"]
        for name, xa, xb in items:
            if xb is None:
                p = T.route(PR[name], s, t); xb = None if p is None else np.asarray(p)
            if xb is None: continue
            ma, mb = mask(xa), mask(xb); jac = float((ma & mb).sum() / max((ma | mb).sum(), 1)); ca = AC.cost2(T.Ly, xa, zs=zs, rates=SOR); cb = AC.cost2(T.Ly, xb, zs=zs, rates=SOR)
            rows.append(dict(quad=q, pair=k, name=name, jaccard=jac, len_inv=ca["length_km"], len_union=cb["length_km"], haz_inv_on_inv=haz(xa, La)[0], haz_union_on_inv=haz(xa, Lb)[0], haz_inv_on_union=haz(xb, La)[0], haz_union_on_union=haz(xb, Lb)[0],
                             p90_union_on_inv=haz(xa, Lb)[1], p90_union_on_union=haz(xb, Lb)[1], cost_inv=ca["cost_total"], cost_union=cb["cost_total"]))
    print("quad", q, flush=True)
df = pd.DataFrame(rows); df.to_csv("a8/results/union_routes.csv", index=False); out = {}
rr = df[df.name != "Real road"]; out["median_jaccard_by_route"] = rr.groupby("name").jaccard.median().round(3).to_dict(); out["median_jaccard_all"] = float(rr.jaccard.median())
out["median_length_ratio_union_over_inv"] = float((rr.len_union / rr.len_inv).median())
real = df[df.name == "Real road"].set_index(["quad", "pair"])
def share_less_hazard(col_route, col_real):
    x = rr.set_index(["quad", "pair"]).join(real[[col_real]], rsuffix="_real"); return {n: float((g[col_route] < g[col_real + "_real"] if col_real + "_real" in g else g[col_route] < g[col_real]).mean()) for n, g in x.groupby("name")}
x = rr.set_index(["quad", "pair"]).join(real[["haz_inv_on_inv", "haz_union_on_inv"]], rsuffix="_real")
out["share_routes_less_hazardous_than_real_inventory_map"] = {n: float((g.haz_inv_on_inv < g.haz_inv_on_inv_real).mean()) for n, g in x.groupby("name")}
out["share_routes_less_hazardous_than_real_union_map"] = {n: float((g.haz_union_on_union < g.haz_union_on_inv_real).mean()) for n, g in x.groupby("name")}
out["median_haz_ratio_to_real_inventory_map"] = {n: float((g.haz_inv_on_inv / g.haz_inv_on_inv_real).median()) for n, g in x.groupby("name")}
out["median_haz_ratio_to_real_union_map"] = {n: float((g.haz_union_on_union / g.haz_union_on_inv_real).median()) for n, g in x.groupby("name")}
c = rr.set_index(["quad", "pair"]).join(real[["cost_inv"]], rsuffix="_real"); out["median_cost_ratio_to_real_inventory_routes"] = {n: float((g.cost_inv / g.cost_inv_real).median()) for n, g in c.groupby("name")}; out["median_cost_ratio_to_real_union_routes"] = {n: float((g.cost_union / g.cost_inv_real).median()) for n, g in c.groupby("name")}
json.dump(out, open("a8/results/union_routes.json", "w"), indent=1); print(json.dumps(out, indent=1))
