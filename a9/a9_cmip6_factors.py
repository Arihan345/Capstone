"""A9: turn downloaded NEX-GDDP-CMIP6 daily rainfall into change factors for the monsoon rain scenarios.
Input: a folder of NetCDF files named like  pr_day_<MODEL>_<ssp>_r1i1p1f1_gn_<YEAR>.nc  (pr in kg m-2 s-1), historical years 1985-2014, future years 2041-2060 (SSP2-4.5 and/or SSP5-8.5),
clipped or not; this script averages over the Dharamshala box (lat 31.9-32.5, lon 76.1-76.6 by default).
Output: a9/cmip6_factors.json with, per model and scenario, the ratio future/historical of the monsoon (JJAS) wet-day p90, p95, p99 and of the wettest 7-day total p95, plus the ensemble median and range.
Use: replace the Clausius-Clapeyron factor of the 2050 scenario (a7/twin.py SCEN 'p95_2050', now 1.8) by the ensemble median ratio of p95 times the p95 baseline stage 1.5, and keep the model range as the uncertainty band.
Usage: python a9/a9_cmip6_factors.py <folder> [--box lat0 lat1 lon0 lon1]   |   python a9/a9_cmip6_factors.py --selftest"""
import sys, os, re, glob, json, numpy as np
import xarray as xr
BOX = (31.9, 32.5, 76.1, 76.6); WET = 1.0  # mm/day
def monsoon_days(da):
    return da.sel(time=da["time"].dt.month.isin([6, 7, 8, 9]))
def series(files, box):
    out = []
    for f in sorted(files):
        ds = xr.open_dataset(f); da = ds["pr"] * 86400.0
        lat = [c for c in da.dims if c.startswith("lat")][0]; lon = [c for c in da.dims if c.startswith("lon")][0]
        sub = da.where((da[lat] >= box[0]) & (da[lat] <= box[1]) & (da[lon] >= box[2]) & (da[lon] <= box[3]), drop=True)
        if sub.size == 0: sub = da.sel({lat: np.mean(box[:2]), lon: np.mean(box[2:])}, method="nearest")
        out.append(monsoon_days(sub.mean([d for d in sub.dims if d != "time"])).values)
    return np.concatenate(out) if out else np.array([])
def stats(x):
    w = x[x >= WET]; r = {f"p{q}": float(np.percentile(w, q)) for q in (90, 95, 99)}
    n = len(x) // 7; r["wk95"] = float(np.percentile(x[: n * 7].reshape(n, 7).sum(1), 95)) if n > 10 else float("nan"); return r
def run(folder, box=BOX):
    fs = glob.glob(os.path.join(folder, "pr_day_*.nc")); groups = {}
    for f in fs:
        m = re.match(r"pr_day_(.+?)_(historical|ssp\d+)_", os.path.basename(f)); y = int(re.search(r"_(\d{4})\.nc$", f).group(1))
        if m: groups.setdefault((m.group(1), m.group(2)), []).append((y, f))
    res = {}
    for model in sorted({k[0] for k in groups}):
        if (model, "historical") not in groups: continue
        h = stats(series([f for y, f in groups[(model, "historical")] if 1985 <= y <= 2014], box))
        for (mm, sc), lst in groups.items():
            if mm != model or sc == "historical": continue
            fu = stats(series([f for y, f in lst if 2041 <= y <= 2060], box)); res.setdefault(sc, {})[model] = {k: fu[k] / h[k] for k in h}
    summ = {sc: {k: dict(median=float(np.nanmedian([v[k] for v in d.values()])), min=float(np.nanmin([v[k] for v in d.values()])), max=float(np.nanmax([v[k] for v in d.values()])), n_models=len(d)) for k in ("p90", "p95", "p99", "wk95")} for sc, d in res.items()}
    json.dump({"per_model": res, "ensemble": summ, "box": box}, open("a9/cmip6_factors.json", "w"), indent=1); print(json.dumps(summ, indent=1))
def selftest():
    import pandas as pd, tempfile
    d = tempfile.mkdtemp(); rng = np.random.default_rng(1)
    for sc, years, scale in (("historical", range(1985, 2015), 1.0), ("ssp245", range(2041, 2061), 1.2)):
        for y in years:
            t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); pr = rng.gamma(0.5, 8.0, (len(t), 3, 3)) * scale / 86400.0
            xr.Dataset({"pr": (("time", "lat", "lon"), pr)}, coords={"time": t, "lat": [32.0, 32.2, 32.4], "lon": [76.2, 76.4, 76.5]}).to_netcdf(f"{d}/pr_day_TESTMODEL_{sc}_r1i1p1f1_gn_{y}.nc")
    run(d)
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest()
    else:
        b = BOX
        if "--box" in sys.argv: i = sys.argv.index("--box"); b = tuple(float(v) for v in sys.argv[i + 1:i + 5])
        run(sys.argv[1], b)
