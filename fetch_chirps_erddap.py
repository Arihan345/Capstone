"""A0 fallback: CHIRPS v2.0 monthly rainfall for the learning tile from NOAA's ERDDAP server, used when data.chc.ucsb.edu resets the connection.
One small request (about 25 x 25 cells x 240 months). Writes the same file as fetch_chirps.py: data/raw/chirps_tile.npz
(monthly_mean, annual_mean, wettest_month, max_month; 0.05 degree cells, north-up).
Usage: python fetch_chirps_erddap.py      (needs internet; about a minute)
If it reports an error about the variable name or the dataset, open https://coastwatch.pfeg.noaa.gov/erddap/griddap/chirps20GlobalMonthlyP05.html and tell me what it lists."""
import io, sys, time, urllib.request, urllib.error, numpy as np, pandas as pd
W, S, E, N = 75.9, 31.9, 77.1, 33.1
Y0 = 2005
BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/chirps20GlobalMonthlyP05.csv"
def fetch(var="precip"):
    q = f"?{var}%5B({Y0}-01-01):1:last%5D%5B({S}):1:({N})%5D%5B({W}):1:({E})%5D"
    last = None
    for att in range(5):
        try:
            req = urllib.request.Request(BASE + q, headers={"User-Agent": "capstone-road-research/1.0"})
            return urllib.request.urlopen(req, timeout=300).read().decode()
        except urllib.error.HTTPError as ex:
            if ex.code in (400, 404): raise SystemExit(f"ERDDAP says {ex.code}: variable name or dataset id is not what I assumed ({var}). {ex.read()[:300]!r}")
            last = ex
        except Exception as ex: last = ex
        print(f"  attempt {att + 1}: {last}; waiting", flush=True); time.sleep(10 * (att + 1))
    raise SystemExit(f"giving up: {last}")
def build(text, var="precip"):
    d = pd.read_csv(io.StringIO(text), skiprows=[1]); d["time"] = pd.to_datetime(d["time"], utc=True).dt.tz_localize(None); d[var] = pd.to_numeric(d[var], errors="coerce"); d.loc[d[var] < 0, var] = np.nan
    ts = pd.DatetimeIndex(sorted(d.time.unique())); lats = np.sort(d.latitude.unique())[::-1]; lons = np.sort(d.longitude.unique())          # north-up like the raster version
    cube = np.full((len(ts), len(lats), len(lons)), np.nan, "float32")
    cube[ts.get_indexer(d.time), np.abs(lats[None, :] - d.latitude.values[:, None]).argmin(1), np.abs(lons[None, :] - d.longitude.values[:, None]).argmin(1)] = d[var].values
    full = [y for y in sorted(set(ts.year)) if (ts.year == y).sum() == 12]                                                                       # use whole years only
    stack = np.array([[cube[(ts.year == y) & (ts.month == m)][0] for m in range(1, 13)] for y in full])
    return stack, full
if __name__ == "__main__":
    stack, full = build(fetch())
    np.savez("data/raw/chirps_tile.npz", west=W, south=S, east=E, north=N, monthly_mean=np.nanmean(stack, 0), annual_mean=np.nanmean(stack.sum(1), 0), wettest_month=np.nanmean(stack.max(1), 0), max_month=np.nanmax(stack, (0, 1)))
    print("saved data/raw/chirps_tile.npz", stack.shape, "years", full[0], "to", full[-1], "| annual mean over tile (mm):", round(float(np.nanmean(stack.sum(1))), 0))
