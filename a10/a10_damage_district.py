"""Coarse independent check of the hazard model against HP PWD road-damage claims by district (Memorandum of Losses 2025, Annexure III, 'District wise detail of roads damages').
Per district: road length and mean hazard along OSM roads inside the seven DEM tiles (home-tile RF applied to the six other tiles = out of sample; the home tile map is the project's own, not out of sample),
versus claimed PWD road loss (Rs lakh), roads closed and damaged-road counts. One monsoon, 12 districts; Spearman rank correlation with a permutation p-value. This is a plausibility check, not a validation.
Output: a10/results/damage_district.csv, damage_district.json. Usage: PYTHONPATH=. python a10/a10_damage_district.py"""
import json, numpy as np, pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon, Point, MultiPolygon
from shapely.ops import unary_union, polygonize
from shapely.prepared import prep
from scipy.stats import spearmanr
from src import config as C
tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
dj = json.load(open("data/raw/osm_districts_hp.json"))["elements"]; D = {}
for rel in dj:
    lines = []
    from shapely.geometry import LineString
    for m in rel["members"]:
        if m["type"] == "way" and m.get("role") in ("outer", "") and "geometry" in m: lines.append(LineString([(p["lon"], p["lat"]) for p in m["geometry"]]))
    polys = list(polygonize(unary_union(lines))); D[rel["tags"]["name"]] = prep(unary_union(polys)) if polys else None
names = [n for n in D if D[n] is not None]; print("districts with polygons:", len(names), "of", len(D))
# claimed loss, 2025 Annexure III district table (Rs lakh), roads closed (MDR+VR+NH), damaged = partially/severely damaged VR km not used (district table has no km)
LOSS = {"Bilaspur": 12446.18, "Chamba": 36050.65, "Hamirpur": 20569.59, "Kangra": 38975.16, "Kullu": 21897.57, "Kinnaur": 1291.4, "Lahaul and Spiti": 3613.89, "Mandi": 69764.18, "Shimla": 54076.51, "Sirmaur": 10524.13, "Solan": 12546.86, "Una": 19230.21}
CLOSED = {"Bilaspur": 0, "Chamba": 24, "Hamirpur": 4, "Kangra": 80, "Kullu": 82, "Kinnaur": 3, "Lahaul and Spiti": 0, "Mandi": 110, "Shimla": 69, "Sirmaur": 45, "Solan": 9, "Una": 10}
TILES = {"N32E076": (76, 32, "tile"), "N31E076": (76, 31, "N31_E076"), "N31E077": (77, 31, "N31_E077"), "N30E077": (77, 30, "N30_E077"), "N32E077": (77, 32, "N32_E077"), "N31E078": (78, 31, "N31_E078"), "N32E078": (78, 32, "N32_E078")}
acc = {n: dict(km=0.0, hz=0.0, hi=0.0, km_home=0.0, hz_home=0.0) for n in names}
for t, (lo, la, key) in TILES.items():
    if key == "tile": d = np.load("models/tile_layers.npz"); lsm = d["lsm"]; f = "data/raw/osm_roads_tile.json"
    else: d = np.load(f"models/a5_tile_{key}.npz"); lsm = d["lsm"]; f = f"data/raw/osm_roads_N{la}_00_E{lo:03d}_00.json"
    x0, y0 = float(d["x0"]), float(d["y0"]); H, W = lsm.shape; j = json.load(open(f)); els = j["elements"] if isinstance(j, dict) else j
    for e in els:
        g = e.get("geometry") or [dict(lon=a, lat=b) for a, b in e.get("coords", [])]
        for p, q in zip(g, g[1:]):
            mx, my = (p["lon"] + q["lon"]) / 2, (p["lat"] + q["lat"]) / 2; L = np.hypot((q["lon"] - p["lon"]) * np.cos(np.radians(my)) * 111.3, (q["lat"] - p["lat"]) * 111.0)
            if L <= 0: continue
            pt = Point(mx, my); dn = next((n for n in names if D[n].contains(pt)), None)
            if dn is None: continue
            X, Y = tr.transform(mx, my); c = int((X - x0) / 30); r = int((y0 - Y) / 30)
            if not (0 <= r < H and 0 <= c < W): continue
            v = float(lsm[r, c]); a = acc[dn]; a["km"] += L; a["hz"] += v * L; a["hi"] += (v > 0.5) * L
            if key == "tile": a["km_home"] += L; a["hz_home"] += v * L
    print("done", t, flush=True)
rows = []
for n in names:
    a = acc[n]; rows.append(dict(district=n, osm_km_covered=round(a["km"]), mean_hazard=a["hz"] / max(a["km"], 1e-9), share_km_hazard_gt_half=a["hi"] / max(a["km"], 1e-9), loss_lakh=LOSS[n], loss_lakh_per_km=LOSS[n] / max(a["km"], 1e-9), roads_closed=CLOSED[n],
                     mean_hazard_outside_home=(a["hz"] - a["hz_home"]) / max(a["km"] - a["km_home"], 1e-9) if a["km"] - a["km_home"] > 50 else np.nan))
df = pd.DataFrame(rows).round(4); df.to_csv("a10/results/damage_district.csv", index=False); print(df.to_string())
rng = np.random.default_rng(0); out = {}
for x, y in [("mean_hazard", "loss_lakh"), ("mean_hazard", "loss_lakh_per_km"), ("mean_hazard", "roads_closed"), ("share_km_hazard_gt_half", "loss_lakh_per_km"), ("osm_km_covered", "loss_lakh"), ("mean_hazard_outside_home", "loss_lakh_per_km")]:
    s = df[[x, y]].dropna(); rho = spearmanr(s[x], s[y])[0]; perm = [spearmanr(s[x], rng.permutation(s[y].values))[0] for _ in range(5000)]; p = float((np.abs(perm) >= abs(rho)).mean()); out[f"{x} vs {y}"] = dict(rho=round(float(rho), 3), p_perm=round(p, 3), n=len(s))
print(json.dumps(out, indent=1)); json.dump(out, open("a10/results/damage_district.json", "w"), indent=1)
