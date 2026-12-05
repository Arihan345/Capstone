"""A11: one continuous, coarse grid of all Himachal Pradesh that the browser can route on (about 340 m cells, 972 x 967) built from the seven 30 m tile caches (94.6% of HP by area; four edge tiles are not downloaded and appear as no-data).
Layers per cell: elevation (mean), slope (mean and 90th-percentile-like max), hazard (home-tile Random Forest, mean and max), tree and built-up share (WorldCover), river share (drainage >0.45 km2), existing road class (OSM engineered roads: 3 trunk/primary/secondary, 2 tertiary, 1 other), inside-HP mask (OSM district boundaries).
Packing: each layer is a byte array, zlib-compressed and base64-coded into site/hp_data.json; the page inflates it with DecompressionStream. Usage: PYTHONPATH=. python a11/a11_hp_grid.py"""
import json, zlib, base64, time, numpy as np, rasterio, rasterio.features
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
from shapely.geometry import LineString, shape
from shapely.ops import linemerge, polygonize, unary_union
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
LON0, LAT1, DLON, DLAT = 75.55, 33.25, 0.0036, 0.003; W = int(round((79.05 - LON0) / DLON)); H = int(round((LAT1 - 30.35) / DLAT)); DST = Affine(DLON, 0, LON0, 0, -DLAT, LAT1)
TILES = {"N32E076": "models/tile_layers.npz", "N31E076": "models/a5_tile_N31_E076.npz", "N31E077": "models/a5_tile_N31_E077.npz", "N30E077": "models/a5_tile_N30_E077.npz", "N32E077": "models/a5_tile_N32_E077.npz", "N31E078": "models/a5_tile_N31_E078.npz", "N32E078": "models/a5_tile_N32_E078.npz"}
L = {k: np.full((H, W), np.nan, "float32") for k in ["elev", "slope", "slopemax", "haz", "hazmax", "tree", "built", "river"]}
def warp(a, tf, res):
    out = np.full((H, W), np.nan, "float32"); reproject(a.astype("float32"), out, src_transform=tf, src_crs="EPSG:32643", src_nodata=np.nan, dst_transform=DST, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=res); return out
def put(k, v): m = np.isnan(L[k]) & np.isfinite(v); L[k][m] = v[m]
for t, f in TILES.items():
    d = np.load(f); tf = Affine(30, 0, float(d["x0"]), 0, -30, float(d["y0"])); bad = d["bad"] if "bad" in d.files else np.zeros(d["dem_f"].shape, bool)
    dem = d["dem_f"].astype("float32"); dem[bad | (dem <= 0)] = np.nan
    put("elev", warp(dem, tf, Resampling.average))
    for src, k, r in (("slope", "slope", Resampling.average), ("slope", "slopemax", Resampling.max), ("lsm", "haz", Resampling.average), ("lsm", "hazmax", Resampling.max)):
        a = d[src].astype("float32"); a[np.isnan(dem)] = np.nan; put(k, warp(a, tf, r))
    lc = d["lc"]; ok = np.isfinite(dem)
    for k, v in (("tree", (lc == 10)), ("built", (lc == 50))): a = v.astype("float32"); a[~ok] = np.nan; put(k, warp(a, tf, Resampling.average))
    st = d["stream"].astype("float32"); st[~ok] = np.nan; put("river", warp(st, tf, Resampling.average)); del d, dem; log("tile", t)
from scipy import ndimage as ndi
v0 = np.isfinite(L["elev"]); dist, idx = ndi.distance_transform_edt(~v0, return_indices=True); near = (~v0) & (dist <= 3)   # tile seams: the warps leave 1 to 2 empty cells where tiles meet; fill them from the nearest valid cell
for k in L: a = L[k]; a[near] = a[idx[0][near], idx[1][near]]
valid = np.isfinite(L["elev"]); log("seam cells filled", int(near.sum()))
# roads
road = np.zeros((H, W), "uint8"); RANK = {"motorway": 3, "trunk": 3, "primary": 3, "secondary": 3, "motorway_link": 3, "trunk_link": 3, "primary_link": 3, "secondary_link": 3, "tertiary": 2, "tertiary_link": 2, "unclassified": 1, "residential": 1}
import glob
for fn in sorted(glob.glob("data/raw/osm_roads_N*_00_E*_00.json")) + ["data/raw/osm_roads_tile.json"]:
    j = json.load(open(fn)); ways = j["elements"] if isinstance(j, dict) else j; by = {1: [], 2: [], 3: []}
    for e in ways:
        tg = e.get("tags", {}); r = RANK.get(tg.get("highway"))
        if not r: continue
        g = e.get("geometry"); pts = [(p["lon"], p["lat"]) for p in g] if g else [tuple(c) for c in e.get("coords", [])]
        if len(pts) >= 2: by[r].append(LineString(pts))
    for r in (1, 2, 3):
        if by[r]: m = rasterio.features.rasterize(((g, 1) for g in by[r]), out_shape=(H, W), transform=DST, fill=0, dtype="uint8", all_touched=True).astype(bool); road[m] = np.maximum(road[m], r)
    log("roads", fn.split("/")[-1], {r: len(v) for r, v in by.items()})
# HP mask from the district relations
ds = json.load(open("data/raw/osm_districts_hp.json"))["elements"]; polys = []
for e in ds:
    ls = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in e.get("members", []) if m.get("type") == "way" and m.get("role") in ("outer", "") and len(m.get("geometry", [])) > 1]
    if ls: polys += list(polygonize(unary_union(linemerge(ls))))
hp = unary_union([p.buffer(0) for p in polys]); inhp = rasterio.features.rasterize([(hp, 1)], out_shape=(H, W), transform=DST, fill=0, dtype="uint8", all_touched=True); log("HP area share of grid", float(inhp.mean()), "| valid inside HP", float((valid & (inhp > 0)).sum() / max((inhp > 0).sum(), 1)))

# ---- extra layers for the six-objective twin: population (people per cell), protected areas, flood-reach index (height above nearest drainage) ----
pop_src = rasterio.open("data/raw/hp_pop_100m.tif"); pa = pop_src.read(1).astype("float32"); pa[~np.isfinite(pa) | (pa < 0)] = 0
pop = np.zeros((H, W), "float32"); reproject(pa, pop, src_transform=pop_src.transform, src_crs=pop_src.crs, dst_transform=DST, dst_crs="EPSG:4326", resampling=Resampling.sum); pop = np.clip(np.nan_to_num(pop), 0, 65535).round().astype("<u2"); log("population layer total", int(pop.sum()))
pj = json.load(open("data/raw/osm_protected_hp.json"))["elements"]; shp = []
for e in pj:
    g = e.get("geometry")
    if g and len(g) > 3:
        try: shp.append(shape({"type": "Polygon", "coordinates": [[(p["lon"], p["lat"]) for p in g]]}).buffer(0))
        except Exception: pass
prot = rasterio.features.rasterize([(g, 1) for g in shp if not g.is_empty], out_shape=(H, W), transform=DST, fill=0, dtype="uint8", all_touched=True) if shp else np.zeros((H, W), "uint8"); log("protected share", float(prot.mean()))
riv = (np.nan_to_num(L["river"]) > 0.08) & valid; dd, ii = ndi.distance_transform_edt(~riv, return_indices=True, sampling=(DLAT * 110.574, DLON * 111.32 * 0.85))
hand = np.nan_to_num(L["elev"]) - np.nan_to_num(L["elev"])[ii[0], ii[1]]; flood = np.clip(1 - np.maximum(hand, 0) / 30.0, 0, 1) * np.exp(-dd / 3.0) * valid; log("flood layer mean", float(flood[valid].mean()))
q = lambda a, s: np.clip(np.nan_to_num(a) * s, 0, 255).round().astype("uint8"); u16 = np.clip(np.nan_to_num(L["elev"], nan=0), 0, 65535).round().astype("<u2")
pack = lambda a: base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()
out = dict(w=W, h=H, lon0=LON0, lat1=LAT1, dlon=DLON, dlat=DLAT, elev=pack(u16), pop=pack(pop), prot=pack(prot), flood=pack(q(flood, 255)), slope=pack(q(L["slope"], 3)), slopemax=pack(q(L["slopemax"], 3)), haz=pack(q(L["haz"], 255)), hazmax=pack(q(L["hazmax"], 255)), tree=pack(q(L["tree"], 100)), built=pack(q(L["built"], 100)), river=pack(q(L["river"], 255)), road=pack(road), inhp=pack(inhp), valid=pack(valid.astype("uint8")),
           notes="Coarse cells about 340 m. Hazard = Random Forest trained on the Dharamshala-tile landslide inventory and applied to every tile (no local landslide records). Slope x3 in bytes (degrees x 3). Four HP edge tiles (about 5% of the area) are no-data.")
json.dump(out, open("site/hp_data.json", "w"), separators=(",", ":")); import os; log("wrote site/hp_data.json", round(os.path.getsize("site/hp_data.json") / 1e6, 2), "MB", "grid", W, H)
