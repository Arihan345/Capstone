"""A9: cost versus hazard frontier for the climate-robust router, with minimax regret and worst-2-scenario cost (CVaR) across the six rainfall scenarios."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = json.load(open('a9/robust_raw.json')); HW = d['hw']; rows = d['rows']; ns = len(d['scen']); npair = d['pairs']
ext = int(np.argmax([0,1.8,2.24,3.08,2.11,2.74]))  # index of the largest shift (99th-percentile day)
R = {}
for r in rows: R.setdefault(r['pair'], {})[r['hw']] = r
res = []
for hw in HW:
    L, hz0, hzx, c0, cx, reg, cv = [], [], [], [], [], [], []
    for p, byhw in R.items():
        if hw not in byhw: continue
        r = byhw[hw]; cs = np.array([s['cost'] for s in r['sc']]); best = np.array([min(byhw[h]['sc'][i]['cost'] for h in byhw) for i in range(ns)])
        L.append(r['len']); hz0.append(r['sc'][0]['hz']); hzx.append(r['sc'][ext]['hz']); c0.append(cs[0]); cx.append(cs[ext])
        reg.append(np.max(cs / best - 1)); cv.append(np.sort(cs)[-2:].mean())
    res.append(dict(hw=hw, n=len(L), length_km=np.mean(L), hz_typical=np.mean(hz0), hz_extreme=np.mean(hzx), cost_typical=np.mean(c0), cost_extreme=np.mean(cx), minimax_regret_pct=100*np.mean(reg), cvar_worst2_cost=np.mean(cv)))
base = res[0]
for r in res:
    r['hz_extreme_change_pct'] = 100*(r['hz_extreme']/base['hz_extreme']-1); r['cost_typical_change_pct'] = 100*(r['cost_typical']/base['cost_typical']-1)
json.dump(res, open('a9/robust_summary.json','w'), indent=1)
print('hw   len   hz_typ  hz_ext  d_hz_ext  cost_typ  d_cost  regret%  cvar')
for r in res: print(f"{r['hw']:>4} {r['length_km']:6.1f} {r['hz_typical']:6.1f} {r['hz_extreme']:7.1f} {r['hz_extreme_change_pct']:+7.1f}% {r['cost_typical']:9.0f} {r['cost_typical_change_pct']:+6.1f}% {r['minimax_regret_pct']:6.1f} {r['cvar_worst2_cost']:8.0f}")
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
x = [r['hz_extreme'] for r in res]; y = [r['cost_typical'] for r in res]
ax[0].plot(x, y, 'o-', color='#6a3d9a')
for r in res: ax[0].annotate(f"x{r['hw']}", (r['hz_extreme'], r['cost_typical']), textcoords='offset points', xytext=(4, 4), fontsize=7)
ax[0].set_xlabel('Hazard length on the extreme day (km, mean of pairs)'); ax[0].set_ylabel('Cost on a typical day (model units)'); ax[0].set_title('(a) Cost against extreme-day hazard', fontsize=9)
ax[1].bar(range(len(res)), [r['minimax_regret_pct'] for r in res], color='#8a8a8a'); ax[1].set_xticks(range(len(res))); ax[1].set_xticklabels([f"x{r['hw']}" for r in res]); ax[1].set_xlabel('Hazard weight'); ax[1].set_ylabel('Worst-scenario regret in cost (%)'); ax[1].set_title('(b) Minimax regret across 6 scenarios', fontsize=9)
plt.tight_layout(); plt.savefig('a9/robust_frontier.png', dpi=220)
