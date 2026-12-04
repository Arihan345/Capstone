"""Download NEX-GDDP-CMIP6 daily rainfall for a small box around Dharamshala from NASA's THREDDS server (NetCDF Subset Service). Standard library only.
Saves  data/cmip6/pr_day_<MODEL>_<scenario>_<YEAR>.nc  (about 0.1 to 0.5 MB each). Re-running skips files already downloaded.
Usage:  python3 a9/a9_fetch_cmip6.py            (6 models, historical 1985-2014, ssp245 and ssp585 2041-2060: about 300 small files)
        python3 a9/a9_fetch_cmip6.py --test     (one model, one year of each, to check the connection first)
NOT tested from my side (no network there): if a request fails, the script prints the URL it tried, so you can paste it into a browser."""
import os, re, sys, time, urllib.request, urllib.error
BASE = "https://ds.nccs.nasa.gov/thredds"; ROOT = "AMES/NEX/GDDP-CMIP6"
MODELS = ["ACCESS-CM2", "CanESM5", "MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM", "EC-Earth3"]
RUNS = [("historical", range(1985, 2015)), ("ssp245", range(2041, 2061)), ("ssp585", range(2041, 2061))]
BOX = dict(north=32.8, south=31.7, west=75.8, east=77.0); OUT = "data/cmip6"
def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "capstone-cmip6"}), timeout=180) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400): return None
            time.sleep(3 * (i + 1))
        except Exception: time.sleep(3 * (i + 1))
    return None
def catalog(model, scen):
    for member in ("r1i1p1f1", "r1i1p1f2", "r4i1p1f1", "r1i1p1f3"):
        xml = get(f"{BASE}/catalog/{ROOT}/{model}/{scen}/{member}/pr/catalog.xml")
        if xml:
            d = {}
            for path, y in re.findall(r'(?:urlPath|ID)="([^"]*pr_day_[^"]*?_(\d{4})[^"/]*\.nc)"', xml.decode("utf8", "ignore")): d[int(y)] = path
            if d: return d
    return {}
def main():
    test = "--test" in sys.argv; os.makedirs(OUT, exist_ok=True); n_ok = n_fail = 0
    for model in (MODELS[:1] if test else MODELS):
        for scen, years in RUNS:
            cat = catalog(model, scen)
            if not cat: print(f"[skip] {model} {scen}: no catalogue found"); continue
            for y in (list(years)[:1] if test else years):
                dest = f"{OUT}/pr_day_{model}_{scen}_{y}.nc"
                if os.path.exists(dest) and os.path.getsize(dest) > 1000: continue
                if y not in cat: print(f"[miss] {model} {scen} {y}"); continue
                url = f"{BASE}/ncss/grid/{cat[y]}?var=pr&north={BOX['north']}&south={BOX['south']}&east={BOX['east']}&west={BOX['west']}&horizStride=1&time_start={y}-01-01T00:00:00Z&time_end={y}-12-31T23:59:59Z&accept=netcdf"
                b = get(url)
                if b and len(b) > 1000: open(dest, "wb").write(b); n_ok += 1; print(f"[ok] {dest} {len(b)//1024} KB")
                else: n_fail += 1; print(f"[fail] {model} {scen} {y}\n   {url}")
    print(f"done: {n_ok} downloaded, {n_fail} failed")
main()
