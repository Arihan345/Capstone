"""Fetch everything needed to extend the study from the four home tiles to all of Himachal Pradesh.  Run this on a machine with normal internet (your Mac), from the project root.
Tiles still missing, with the share of HP area each holds (computed from data/raw/osm_districts_hp.json):
  core   N32E077 16.7%  (Lahaul, upper Kullu, east Chamba)   N31E078 11.8%  (Kinnaur, Shimla east)   N32E078 6.4%  (Spiti, upper Kinnaur)      -> with the four home tiles: 94.6% of HP
  edges  N32E075 3.3%  (west Chamba)   N33E076 2.1%  (Pangi, north Lahaul)   N30E076 0.6%   N31E075 0.3%                                       -> 100% of HP
Usage:
  python fetch_hp_full.py --dry-run                 show the plan and URLs, download nothing
  python fetch_hp_full.py                           core tiles: DEM + WorldCover + OSM roads
  python fetch_hp_full.py --edges                   core plus the four edge tiles
  python fetch_hp_full.py --dem-only                DEM tiles only (about 5 minutes, 30 to 60 MB each); good first test
  python fetch_hp_full.py --no-roads                DEM and WorldCover only (skip the slow OSM step)
  python fetch_hp_full.py N32_00_E077_00            named tile(s) only
Safe to stop and rerun: finished files are kept and skipped, OSM chunks resume. Step order is DEM, then WorldCover, then roads, so the quick parts finish first.
Outputs (same names the pipeline already uses): data/raw/Copernicus_DSM_COG_10_<tile>_DEM.tif, data/raw/worldcover_<tile>.tif, data/raw/osm_roads_<tile>.json, plus data/raw/hp_fetch_report.json.
Needs: python 3.9+, rasterio, numpy (the DEM step needs only the standard library; rasterio is used for WorldCover and for checking files)."""
import sys, json, time, urllib.request, urllib.parse, urllib.error
from pathlib import Path
A = sys.argv[1:]; flags = {a for a in A if a.startswith("--")}; named = [a for a in A if not a.startswith("--")]
CORE = ["N32_00_E077_00", "N31_00_E078_00", "N32_00_E078_00"]; EDGES = ["N32_00_E075_00", "N33_00_E076_00", "N30_00_E076_00", "N31_00_E075_00"]
TILES = named or (CORE + (EDGES if "--edges" in flags else []))
out = Path("data/raw"); out.mkdir(parents=True, exist_ok=True); report = {}; fails = []
UA = {"User-Agent": "capstone-road-research/1.0"}
def ll(t): return int(t[1:3]), int(t[8:11])
def get(url, dst, tries=4):
    last = None
    for a in range(tries):
        try:
            tmp = Path(str(dst) + ".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20): f.write(chunk)
            tmp.rename(dst); return
        except urllib.error.HTTPError as ex:
            if ex.code == 404: raise
            last = ex
        except Exception as ex: last = ex
        print(f"   attempt {a + 1} failed: {last}; retrying", flush=True); time.sleep(5 * (a + 1))
    raise RuntimeError(last)
def dem_url(t): n = f"Copernicus_DSM_COG_10_{t}_DEM"; return n, f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
def wc_url(t):
    la, lo = ll(t); cell = f"N{(la // 3) * 3:02d}E{(lo // 3) * 3:03d}"
    return f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{cell}_Map.tif"
def check_dem(p):
    try:
        import rasterio, numpy as np
        with rasterio.open(p) as s:
            a = s.read(1, out_shape=(600, 600)); ok = np.isfinite(a) & (a > -100)
            return dict(ok=bool(ok.mean() > 0.01), shape=[s.height, s.width], crs=str(s.crs), valid_share=round(float(ok.mean()), 3), elev_min=float(a[ok].min()) if ok.any() else None, elev_max=float(a[ok].max()) if ok.any() else None)
    except ImportError: return dict(ok=p.stat().st_size > 1e6, note="rasterio not installed; size check only")
def dem(t):
    n, url = dem_url(t); dst = out / f"{n}.tif"
    if dst.exists() and dst.stat().st_size > 1e6: print("have", dst.name); return
    print("DEM", n, flush=True); t0 = time.time()
    try: get(url, dst)
    except urllib.error.HTTPError as ex: raise RuntimeError(f"{ex.code} for {url} (tile may not exist in the Copernicus archive)")
    print(f"  saved {dst.name} {dst.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s")
def landcover(t):
    import rasterio, numpy as np
    from rasterio.windows import from_bounds
    la, lo = ll(t); dst = out / f"worldcover_{t}.tif"
    if dst.exists(): print("have", dst.name); return
    url = wc_url(t); print("WorldCover", t, "from", url.split("/")[-1], flush=True); W, S, E, N = lo - 0.0001, la + 0.0001, lo + 0.9999, la + 1.0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"), rasterio.open(url) as src:
        arr = src.read(1, window=from_bounds(W, S, E, N, src.transform), out_shape=(3600, 3600), resampling=rasterio.enums.Resampling.nearest)
    prof = dict(driver="GTiff", height=3600, width=3600, count=1, dtype="uint8", crs="EPSG:4326", transform=rasterio.transform.from_bounds(W, S, E, N, 3600, 3600), compress="deflate")
    tmp = Path(str(dst) + ".part")
    with rasterio.open(tmp, "w", **prof) as d: d.write(arr, 1)
    tmp.rename(dst); u, c = np.unique(arr, return_counts=True); print("  saved", dst.name, {int(k): round(float(v), 1) for k, v in zip(u, 100 * c / c.sum()) if v / c.sum() > .01})
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter", "https://overpass.openstreetmap.fr/api/interpreter"]
HW = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
def post(q, tries=8):
    last = None
    for a in range(tries):
        try:
            req = urllib.request.Request(MIRRORS[a % len(MIRRORS)], data=urllib.parse.urlencode({"data": q}).encode(), headers=UA); return json.load(urllib.request.urlopen(req, timeout=300))
        except Exception as ex: last = ex; w = min(10 * (a + 1), 60); print(f"   {MIRRORS[a % len(MIRRORS)].split('/')[2]}: {ex}; waiting {w}s", flush=True); time.sleep(w)
    raise RuntimeError(last)
def box(s, w, n, e, depth=0):
    try: return post(f'[out:json][timeout:240];way["highway"~"^({HW})$"]({s},{w},{n},{e});out geom tags;')
    except RuntimeError:
        if depth >= 2: raise
        print(f"   splitting box (level {depth + 1})", flush=True); ms, mw = (s + n) / 2, (w + e) / 2; els = {}
        for a in [(s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)]:
            for el in box(*a, depth + 1).get("elements", []): els[el["id"]] = el
            time.sleep(5)
        return {"elements": list(els.values())}
def roads(t):
    la, lo = ll(t); dst = out / f"osm_roads_{t}.json"
    if dst.exists(): print("have", dst.name); return
    cd = out / f"osm_{t}_chunks"; cd.mkdir(exist_ok=True); els = {}
    for i in range(4):
        for j in range(4):
            cf = cd / f"chunk_{i}_{j}.json"
            if not cf.exists():
                s, w = la + i * .25, lo + j * .25; data = box(s, w, s + .25, w + .25); tmp = cf.with_suffix(".part"); json.dump(data, open(tmp, "w")); tmp.rename(cf); time.sleep(5)
            for el in json.load(open(cf)).get("elements", []): els[el["id"]] = el
            print(f"  {t} chunk {i * 4 + j + 1}/16, {len(els)} ways so far", flush=True)
    json.dump({"elements": list(els.values())}, open(dst, "w")); print("  saved", dst.name, len(els), "ways")
def step(name, fn, t):
    try: fn(t); report.setdefault(t, {})[name] = "ok"
    except Exception as ex: print(f"  !! {name} {t} failed: {ex}", flush=True); report.setdefault(t, {})[name] = f"FAILED: {ex}"; fails.append((name, t))
print("tiles:", TILES)
if "--dry-run" in flags:
    for t in TILES:
        print(f"  {t}: {dem_url(t)[1]}"); print(f"      WorldCover {wc_url(t)}"); print(f"      OSM Overpass, 16 chunks of 0.25 degree, bbox lat {ll(t)[0]}-{ll(t)[0] + 1} lon {ll(t)[1]}-{ll(t)[1] + 1}")
    sys.exit(0)
for t in TILES: step("dem", dem, t)
if "--dem-only" not in flags:
    for t in TILES: step("worldcover", landcover, t)
    if "--no-roads" not in flags:
        for t in TILES: step("roads", roads, t)
print("\nverification")
for t in TILES:
    p = out / f"Copernicus_DSM_COG_10_{t}_DEM.tif"
    if p.exists(): report[t]["dem_check"] = check_dem(p); print(f"  {t} DEM:", report[t]["dem_check"])
json.dump(report, open(out / "hp_fetch_report.json", "w"), indent=1)
print("\nfailed steps:", fails or "none"); print("report: data/raw/hp_fetch_report.json  (send me this file plus the new tiles)")
