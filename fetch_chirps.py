"""A0: rainfall climatology from CHIRPS v2.0 monthly (about 5 km), clipped to our tile.
Downloads one month at a time, clips, deletes the download. Resumable.
Output: data/raw/chirps/clip_YYYY_MM.npy and data/raw/chirps_tile.npz  (monthly mean, annual mean, wettest-month mean, max monthly).
Usage: python fetch_chirps.py     (needs internet, ~15-40 min for 2005-2024)"""
import gzip, shutil, urllib.request, time, numpy as np, rasterio
from rasterio.windows import from_bounds
from pathlib import Path
W, S, E, N = 75.9, 31.9, 77.1, 33.1
Y0, Y1 = 2005, 2024
BASE = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/chirps-v2.0.{y}.{m:02d}.tif.gz"
out = Path("data/raw/chirps"); out.mkdir(parents=True, exist_ok=True)
for y in range(Y0, Y1 + 1):
    for m in range(1, 13):
        f = out / f"clip_{y}_{m:02d}.npy"
        if f.exists(): continue
        gz = out / "tmp.tif.gz"; tif = out / "tmp.tif"
        got = False
        for att in range(6):
            for ext in (".tif.gz", ".tif"):
                try:
                    req = urllib.request.Request(BASE.format(y=y, m=m)[:-len(".tif.gz")] + ext, headers={"User-Agent": "Mozilla/5.0 capstone-road-research/1.0"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(gz, "wb") as g: shutil.copyfileobj(r, g)
                    if ext == ".tif.gz":
                        with gzip.open(gz, "rb") as a, open(tif, "wb") as b: shutil.copyfileobj(a, b)
                    else: gz.replace(tif)
                    got = True; break
                except Exception as ex:
                    print(f"  {y}-{m:02d} {ext} attempt {att+1}: {ex}", flush=True)
                    if "429" in str(ex): time.sleep(30 * (att + 1))
            if got: break
            time.sleep(10)
        if not got: raise SystemExit(f"giving up on {y}-{m:02d}; wait a few minutes and rerun to resume")
        time.sleep(2)
        with rasterio.open(tif) as ds:
            a = ds.read(1, window=from_bounds(W, S, E, N, ds.transform)).astype("float32"); a[a < 0] = np.nan
        np.save(f, a); tif.unlink(); gz.unlink(); print(f"{y}-{m:02d} ok {a.shape}", flush=True)
stack = np.array([[np.load(out / f"clip_{y}_{m:02d}.npy") for m in range(1, 13)] for y in range(Y0, Y1 + 1)])   # year, month, h, w
np.savez("data/raw/chirps_tile.npz", west=W, south=S, east=E, north=N, monthly_mean=np.nanmean(stack, 0),
         annual_mean=np.nanmean(stack.sum(1), 0), wettest_month=np.nanmean(stack.max(1), 0), max_month=np.nanmax(stack, (0, 1)))
print("saved data/raw/chirps_tile.npz", stack.shape)
