"""A5 data fetch. Run on a machine with normal internet (the cloud sandbox and the Mac shell cannot reach these hosts).
Default tiles hold most of the remaining Himachal landslide inventory: N31E076 (1304 distinct events), N31E077 (1675), N30E077 (1485).
  python a5/a5_fetch.py                  DEM tiles only (needed for the hazard-transfer test; about 100 MB)
  python a5/a5_fetch.py --landcover      also ESA WorldCover 2021 for each tile (needed for route transfer)
  python a5/a5_fetch.py --roads          also OpenStreetMap roads for each tile (needed for route transfer; 5 to 20 minutes per tile)
  python a5/a5_fetch.py N31_00_E076_00   one tile only (flags can be combined)
Outputs: data/raw/Copernicus_DSM_COG_10_<tile>_DEM.tif, data/raw/worldcover_<tile>.tif, data/raw/osm_roads_<tile>.json"""
import sys, json, time, urllib.request, urllib.parse
from pathlib import Path
args = [a for a in sys.argv[1:] if not a.startswith("--")]; flags = {a for a in sys.argv[1:] if a.startswith("--")}
TILES = args or ["N31_00_E076_00", "N31_00_E077_00", "N30_00_E077_00"]
out = Path("data/raw"); out.mkdir(parents=True, exist_ok=True)
def ll(t): return int(t[1:3]), int(t[8:11])             # lat0, lon0 of the tile's lower-left corner
def get(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "capstone-road-research/1.0"})
    tmp = Path(str(dst) + ".part")
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20): f.write(chunk)
    tmp.rename(dst)
def dem(t):
    name = f"Copernicus_DSM_COG_10_{t}_DEM"; dst = out / f"{name}.tif"
    if dst.exists() and dst.stat().st_size > 1e6: return print("have", dst)
    print("fetching", name, flush=True); get(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif", dst); print("  saved", dst, round(dst.stat().st_size / 1e6, 1), "MB")
def landcover(t):
    import rasterio, numpy as np
    from rasterio.windows import from_bounds
    la, lo = ll(t); dst = out / f"worldcover_{t}.tif"
    if dst.exists(): return print("have", dst)
    cell = f"N{(la // 3) * 3:02d}E{(lo // 3) * 3:03d}"           # WorldCover files are 3 degree cells named by their lower-left corner
    url = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{cell}_Map.tif"; print("reading", url, flush=True)
    W, S, E, N = lo - 0.0001, la + 0.0001, lo + 0.9999, la + 1.0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"), rasterio.open(url) as src:
        arr = src.read(1, window=from_bounds(W, S, E, N, src.transform), out_shape=(3600, 3600), resampling=rasterio.enums.Resampling.nearest)
    prof = dict(driver="GTiff", height=3600, width=3600, count=1, dtype="uint8", crs="EPSG:4326", transform=rasterio.transform.from_bounds(W, S, E, N, 3600, 3600), compress="deflate")
    tmp = Path(str(dst) + ".part")
    with rasterio.open(tmp, "w", **prof) as d: d.write(arr, 1)
    tmp.rename(dst)
    u, c = np.unique(arr, return_counts=True); print("  saved", dst, dict(zip(u.tolist(), (100 * c / c.sum()).round(1).tolist())))
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.openstreetmap.fr/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
HW = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
def post(q, tries=8):
    """One Overpass query. Rotates mirrors and backs off on 502/504/429 (the public servers are often overloaded)."""
    last = None
    for a in range(tries):
        try:
            req = urllib.request.Request(MIRRORS[a % len(MIRRORS)], data=urllib.parse.urlencode({"data": q}).encode(), headers={"User-Agent": "capstone-road-research/1.0"})
            return json.load(urllib.request.urlopen(req, timeout=300))
        except Exception as ex:
            last = ex; wait = min(10 * (a + 1), 60); print(f"   {MIRRORS[a % len(MIRRORS)].split('/')[2]}: {ex}; waiting {wait}s", flush=True); time.sleep(wait)
    raise RuntimeError(last)
def box(s, w, n, e, depth=0):
    """A box; if every try fails, cut it into four and merge (smaller queries are easier for the servers)."""
    try: return post(f'[out:json][timeout:240];way["highway"~"^({HW})$"]({s},{w},{n},{e});out geom tags;')
    except RuntimeError as ex:
        if depth >= 2: raise
        print(f"   splitting box into 4 (level {depth + 1})", flush=True); ms, mw = (s + n) / 2, (w + e) / 2; els = {}
        for a in [(s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)]:
            for el in box(*a, depth + 1).get("elements", []): els[el["id"]] = el
            time.sleep(5)
        return {"elements": list(els.values())}
def roads(t):
    la, lo = ll(t); dst = out / f"osm_roads_{t}.json"
    if dst.exists(): return print("have", dst)
    cd = out / f"osm_{t}_chunks"; cd.mkdir(exist_ok=True); els = {}
    for i in range(4):
        for j in range(4):                                       # 16 chunks of 0.25 degree; each finished chunk is kept, so a rerun resumes
            cf = cd / f"chunk_{i}_{j}.json"
            if not cf.exists():
                s, w = la + i * 0.25, lo + j * 0.25; data = box(s, w, s + 0.25, w + 0.25); tmp = cf.with_suffix(".part"); json.dump(data, open(tmp, "w")); tmp.rename(cf); time.sleep(5)
            for el in json.load(open(cf)).get("elements", []): els[el["id"]] = el
            print(f"  {t} chunk {i * 4 + j + 1}/16, {len(els)} ways so far", flush=True)
    json.dump({"elements": list(els.values())}, open(dst, "w")); print("  saved", dst)
for t in TILES:
    dem(t)
    if "--landcover" in flags: landcover(t)
    if "--roads" in flags: roads(t)
