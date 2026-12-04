"""Hazard transfer to the 3 new Himachal tiles, split in steps so each step fits in ~4 GB of RAM.
  python a5/a5_hazard_newtiles_run.py dump home|N31_00_E078_00|N32_00_E077_00|N32_00_E078_00   (build features, sample 5 seeds, save a small npz)
  python a5/a5_hazard_newtiles_run.py fit                                                     (transfer, in-region and reverse AUC from the npz files)"""
import sys, json, importlib.util, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("h", "a5/a5_hazard_transfer_newtiles.py"); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
SEEDS = 5; D = Path("a5/results/_cache"); D.mkdir(parents=True, exist_ok=True)
HOME = ("Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif", (75.9999, 32.0001, 76.9999, 33.0))
TG = {"N31_00_E078_00": (31, 78), "N32_00_E077_00": (32, 77), "N32_00_E078_00": (32, 78)}
mode = sys.argv[1]
if mode == "dump":
    k = sys.argv[2]
    if k == "home": T = h.load_tile(h.C.RAW / HOME[0], HOME[1], "N32E076 (home)")
    else: la, lo = TG[k]; T = h.load_tile(h.C.RAW / f"Copernicus_DSM_COG_10_{k}_DEM.tif", (lo - 0.0001, la + 0.0001, lo + 0.9999, la + 1.0), k.replace("_00", ""))
    out = {"names": np.array(T["names"]), "elev": np.array(T["elev"]), "n_pos": np.array(len(T["pos"])), "label": np.array(T["label"])}
    for sd in range(SEEDS):
        X, y, xy = h.draw(T, sd); out[f"X{sd}"], out[f"y{sd}"], out[f"xy{sd}"] = X, y, xy
    np.savez_compressed(D / f"{k}.npz", **out); print("saved", k, {sd: int(len(out[f'y{sd}'])) for sd in range(SEEDS)})
else:
    def ld(k):
        z = np.load(D / f"{k}.npz"); T = {"label": str(z["label"]), "names": list(z["names"]), "elev": tuple(z["elev"]), "pos": [0] * int(z["n_pos"]), "cache": {sd: (z[f"X{sd}"], z[f"y{sd}"], z[f"xy{sd}"]) for sd in range(SEEDS)}}; return T
    S = ld("home"); rows = []; meta = {}
    for k in TG:
        if not (D / f"{k}.npz").exists(): print("skip", k); continue
        T = ld(k); rows += h.run(S, T, SEEDS); meta[T["label"]] = dict(n_landslides=len(T["pos"]), elev_m=T["elev"])
        pd.DataFrame(rows).to_csv("a5/results/hazard_transfer_newtiles.csv", index=False)
    df = pd.DataFrame(rows); print(df.groupby(["target", "variant", "model"])[["transfer_auc", "in_region_auc", "reverse_auc"]].agg(["mean", "std"]).round(3).to_string())
    json.dump({"source_elev_m": S["elev"], "targets": meta}, open("a5/results/hazard_transfer_newtiles_meta.json", "w"), indent=1)
