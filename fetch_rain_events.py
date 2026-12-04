"""A3 data: daily rainfall (ERA5 reanalysis via the free Open-Meteo archive API, no key) for every dated landslide in the Himalayan band.
Reads data/raw/Global_Landslide_Catalog_Export_rows.csv, snaps events to 0.25 degree cells, and downloads 2006-12-01..2018-12-31 daily rainfall per cell.
Output: data/raw/rain_era5_cells.json  {cell: {lat, lon, start, mm:[...]}}. Resumable (saves after every cell).
Usage: python fetch_rain_events.py      about 10-25 minutes, ~200 requests"""
import json, time, urllib.request, urllib.parse
import pandas as pd
from pathlib import Path
START, END = "2006-12-01", "2018-12-31"
d = pd.read_csv("data/raw/Global_Landslide_Catalog_Export_rows.csv"); d["dt"] = pd.to_datetime(d.event_date, errors="coerce", format="mixed")
h = d[(d.latitude.between(28, 35)) & (d.longitude.between(73, 81)) & (d.country_name == "India") & d.dt.notna()]
pts = list(zip(h.latitude, h.longitude))
try:
    import geopandas as gpd
    g = gpd.read_file("data/raw/HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp"); g = g[(g.latitude.between(28, 35)) & (g.longitude.between(73, 81)) & (g.ctry_name == "India")]
    pts += list(zip(g.latitude, g.longitude)); print("HMA catalogue added:", len(g), "events")
except Exception as ex: print("HMA catalogue not read:", ex)
cells = {}
for lat, lon in pts:
    la, lo = round(lat * 4) / 4, round(lon * 4) / 4; cells[f"{la:.2f}_{lo:.2f}"] = (la, lo)
cells["32.25_76.25"] = (32.25, 76.25)     # Dharamshala study area
out = Path("data/raw/rain_era5_cells.json"); res = json.loads(out.read_text()) if out.exists() else {}
print(len(cells), "cells;", len(res), "already done", flush=True)
for i, (k, (la, lo)) in enumerate(sorted(cells.items())):
    if k in res and len(res[k]["mm"]) >= 4000: continue
    q = urllib.parse.urlencode({"latitude": la, "longitude": lo, "start_date": START, "end_date": END, "daily": "precipitation_sum", "timezone": "Asia/Kolkata"})
    for att in range(6):
        try:
            req = urllib.request.Request("https://archive-api.open-meteo.com/v1/archive?" + q, headers={"User-Agent": "capstone-road-research/1.0"})
            j = json.load(urllib.request.urlopen(req, timeout=120))
            res[k] = {"lat": la, "lon": lo, "start": j["daily"]["time"][0], "mm": j["daily"]["precipitation_sum"]}; break
        except Exception as ex:
            print(f"  {k} attempt {att+1}: {ex}", flush=True); time.sleep(20 * (att + 1))
    else: out.write_text(json.dumps(res)); raise SystemExit(f"stopped at {k}; wait a few minutes and rerun to resume")
    out.write_text(json.dumps(res)); print(f"{i+1}/{len(cells)} {k} ok", flush=True); time.sleep(1.5)
print("saved", out, len(res), "cells")
