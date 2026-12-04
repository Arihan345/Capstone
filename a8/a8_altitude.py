"""A8 item 8: how much of the existing road network sits above 2,100 m, where the PMGSY SOR adds a high-altitude surcharge to manpower (7% to 186%) and machine rates (3% to 30%)? Per tile, from OSM roads and the DEM.
The surcharge applies to manpower and machine cost only; the shares of labour and machinery in a through rate are ASSUMED at 30% each, so the cost uplift is indicative. Output: a8/results/altitude_surcharge_by_tile.csv"""
import json, numpy as np, pandas as pd, rasterio
from rasterio.transform import rowcol
from src import config as C
BANDS = [(2100, .07, .03), (2401, .15, .06), (2701, .25, .09), (3001, .32, .12), (3301, .48, .15), (3601, .66, .18), (3901, .86, .21), (4201, 1.08, .24), (4501, 1.32, .27), (4801, 1.86, .30)]
def sur(z):
    m = k = 0
    for lo, a, b in BANDS:
        if z >= lo: m, k = a, b
    return m, k
LAB, MAC = 0.30, 0.30; rows = []
for t, (lo, la) in {"N32E076": (76, 32), "N31E076": (76, 31), "N31E077": (77, 31), "N30E077": (77, 30), "N32E077": (77, 32), "N31E078": (78, 31), "N32E078": (78, 32)}.items():
    f = f"data/raw/osm_roads_N{la}_00_E{lo:03d}_00.json" if t != "N32E076" else "data/raw/osm_roads_tile.json"
    d = json.load(open(f)); els = d["elements"] if isinstance(d, dict) else d
    with rasterio.open(C.RAW / f"Copernicus_DSM_COG_10_N{la}_00_E{lo:03d}_00_DEM.tif") as s: dem = s.read(1); tf = s.transform
    km = []; z = []
    for e in els:
        g = e.get("geometry") or [dict(lon=a, lat=b) for a, b in e.get("coords", [])]
        for p, q in zip(g, g[1:]):
            L = np.hypot((q["lon"] - p["lon"]) * np.cos(np.radians(la + .5)) * 111.3, (q["lat"] - p["lat"]) * 111.0); r, c = rowcol(tf, (p["lon"] + q["lon"]) / 2, (p["lat"] + q["lat"]) / 2)
            if 0 <= r < dem.shape[0] and 0 <= c < dem.shape[1]: km.append(L); z.append(float(dem[r, c]))
    km = np.array(km); z = np.array(z); up = np.array([LAB * sur(v)[0] + MAC * sur(v)[1] for v in z])
    o = np.argsort(z); cw = np.cumsum(km[o]) / km.sum(); med = float(z[o][np.searchsorted(cw, .5)])
    rows.append(dict(tile=t, road_km=round(km.sum()), median_elev_m=round(med), share_above_2100=round(km[z >= 2100].sum() / km.sum(), 3), share_above_3000=round(km[z >= 3000].sum() / km.sum(), 3), mean_cost_uplift_pct=round(100 * float((km * up).sum() / km.sum()), 1)))
df = pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv("a8/results/altitude_surcharge_by_tile.csv", index=False)
