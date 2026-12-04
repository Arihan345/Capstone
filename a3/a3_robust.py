"""A3 robustness: does the rainfall effect survive (a) stricter location accuracy and (b) dropping the largest cell cluster?
Run: PYTHONPATH=. python a3/a3_robust.py   -> a3/results/robustness.csv"""
import sys, numpy as np, pandas as pd
sys.path[:0] = ["a3", "."]
import a3_rain as A
glc = "data/raw/Global_Landslide_Catalog_Export_rows.csv"; hma = "data/raw/HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp"
rain = A.load_rain("data/raw/rain_era5_cells.json"); base = A.load_events(glc, hma, 10.0)
top = base.cell.value_counts(); big = top.index[0]; print("largest cell", big, int(top.iloc[0]), "of", len(base))
variants = {"baseline (accuracy <= 10 km)": base, "accuracy <= 5 km": A.load_events(glc, hma, 5.0), "accuracy <= 1 km": A.load_events(glc, hma, 1.0),
            f"drop largest cell {big}": base[base.cell != big], "drop top 3 cells": base[~base.cell.isin(top.index[:3])]}
rows = []
for name, ev in variants.items():
    runs = []
    for s in range(5):
        X, S, meta = A.build_strata(ev, rain, k=10, seed=s)
        if len(X) < 40: break
        res, fit = A.fit_and_test(X, S, meta, 2013); runs.append(res)
    if not runs: rows.append(dict(variant=name, n_events=len(ev), note="too few events")); continue
    g = [r["rain_gain_over_seasonal"] for r in runs if "rain_gain_over_seasonal" in r]
    ts = lambda k: [r["temporal_split"][k]["test_auc"] for r in runs if r["temporal_split"].get(k)]
    beta = np.mean([[r["final_beta_rain_adjusted_for_season"][f] for f in A.FEATS] for r in runs], 0)
    rows.append(dict(variant=name, n_events=len(runs[0] and ev), n_strata=runs[0]["n_events"], n_test=runs[0]["n_test"], auc_rain_seasonal=round(float(np.mean(ts("rainfall + seasonal"))), 3), auc_seasonal=round(float(np.mean(ts("seasonal only"))), 3),
                     gain=round(float(np.mean([x["auc_gain"] for x in g])), 3), seeds_ci_above_0=f'{sum(x["adds_information"] for x in g)}/{len(g)}', beta_sum=round(float(beta.sum()), 3)))
df = pd.DataFrame(rows); print(df.to_string(index=False)); import os; os.makedirs("a3/results", exist_ok=True); df.to_csv("a3/results/robustness.csv", index=False)
