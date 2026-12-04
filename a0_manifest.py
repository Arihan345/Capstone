"""A0: data manifest. One row per source: origin, licence, retrieval date, resolution, CRS, file checksums, status, and which module uses it.
Usage: python a0_manifest.py          -> writes data/manifest.json and docs/DATA_MANIFEST.md
Licences marked 'VERIFY' were not confirmed by me; such a source is research-only until you confirm."""
import hashlib, json, datetime as dt
from pathlib import Path
R = Path("data/raw")
REGISTER = [
 dict(id="dem_glo30", name="Copernicus GLO-30 DEM, tile N32 E076", origin="Copernicus DEM (AWS Open Data / ESA)", licence="Copernicus DEM licence: free use with attribution", files=["Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif"], resolution="30 m", tier=1, feeds="all terrain features", fetch="manual (done)"),
 dict(id="osm_roads", name="OpenStreetMap roads, tile 76-77 E 32-33 N", origin="OSM via Overpass API", licence="ODbL 1.0, attribution to OpenStreetMap contributors", files=["osm_roads_tile.json"], resolution="vector", tier=1, feeds="A1 training and testing", fetch="python fetch_osm_roads.py"),
 dict(id="worldcover", name="ESA WorldCover 2021 v200", origin="ESA WorldCover (AWS S3 COG)", licence="CC BY 4.0", files=["worldcover_tile.tif"], resolution="10 m (resampled to 30 m)", tier=1, feeds="A1 land-cover factor, hazard", fetch="python fetch_worldcover.py"),
 dict(id="hp_landslides", name="Himachal Pradesh landslide inventory", origin="Compiled inventory in data/raw/hp_landslides.csv (original publisher not recorded in this repo)", licence="VERIFY (unknown): research use only until confirmed", files=["hp_landslides.csv"], resolution="point", tier=1, feeds="hazard model", fetch="manual (done)"),
 dict(id="nasa_glc", name="NASA Global Landslide Catalog (export)", origin="NASA Open Data Portal", licence="NASA open data: free use with citation (VERIFY wording before publication)", files=["Global_Landslide_Catalog_Export_rows.csv"], resolution="point, dated, 1 to 50 km location accuracy", tier=1, feeds="A3 dated events", fetch="manual (done)"),
 dict(id="hma_landslides", name="HMA Landslide Catalog v2 (point, polygon)", origin="NASA / HiMAT product; every row is imported from the NASA GLC", licence="same as NASA GLC", files=["HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp", "HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.dbf"], resolution="point, dated 1990-2018", tier=1, feeds="A3 dated events (adds 2017-2018)", fetch="manual (done)"),
 dict(id="ref_roads", name="10 reference roads, Dharamshala", origin="derived from OSM by fetch_roads.py", licence="ODbL (derived)", files=["ref_roads.json"], resolution="vector", tier=1, feeds="calibration and baseline only", fetch="python fetch_roads.py"),
 dict(id="rain_era5", name="ERA5 daily rainfall per landslide cell, 2006-2018", origin="ECMWF ERA5 reanalysis via the Open-Meteo archive API", licence="VERIFY: ERA5 is CC BY 4.0; Open-Meteo free tier is non-commercial", files=["rain_era5_cells.json"], resolution="0.25 degree, daily", tier=1, feeds="A3", fetch="python fetch_rain_events.py"),
 dict(id="osm_context", name="OSM buildings (study area), places, bridges, hospitals and schools", origin="OSM via Overpass API", licence="ODbL 1.0", files=["osm_context.json"], resolution="vector", tier=2, feeds="A2 exposure weight", fetch="python fetch_osm_context.py"),
 dict(id="damage_records", name="PWD / SDMA road damage and closure records (lon, lat, count)", origin="HP PWD / SDMA (via Dr. Chopra)", licence="to be agreed", files=["damage_records.csv"], resolution="tabular", tier=2, feeds="A2 validation", fetch="you supply"),
 dict(id="soil", name="SoilGrids (clay, sand, depth to bedrock)", origin="ISRIC", licence="CC BY 4.0 (VERIFY)", files=["soilgrids_tile.npz"], resolution="250 m", tier=2, feeds="hazard (admission test pending)", fetch="python fetch_soil.py"),
 dict(id="geology", name="GSI geology / GLiM lithology, faults", origin="GSI Bhukosh / Univ. Hamburg", licence="VERIFY", files=[], resolution="vector", tier=2, feeds="hazard", fetch="not fetched"),
 dict(id="pmgsy", name="PMGSY road network", origin="OMMS / PMGSY portal", licence="VERIFY", files=[], resolution="vector", tier=2, feeds="A1 training", fetch="not fetched"),
 dict(id="buildings_pop", name="Building footprints and population", origin="OSM buildings, WorldPop", licence="ODbL / CC BY 4.0", files=[], resolution="vector / 100 m", tier=2, feeds="A2 exposure", fetch="not fetched"),
 dict(id="pwd_rates", name="HP PWD schedule of rates (JSON of A2 rates, see a2_eval --rates)", origin="HP PWD (via Dr. Chopra)", licence="to be agreed", files=["pwd_rates.json"], resolution="tabular", tier=2, feeds="A2", fetch="you supply"),
 dict(id="sentinel", name="Sentinel-1/2 scene stacks", origin="Copernicus Data Space", licence="free, open (Copernicus)", files=[], resolution="10 m", tier=2, feeds="A0 scar mapping", fetch="not fetched"),
 dict(id="second_region", name="Second region DEM, roads, land cover", origin="same sources as above", licence="same", files=[], resolution="30 m", tier=2, feeds="A5", fetch="not fetched"),
]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def raster_info(p):
    try:
        import rasterio
        with rasterio.open(p) as d: return dict(crs=str(d.crs), shape=[d.height, d.width], bounds=[round(x, 5) for x in d.bounds])
    except Exception: return {}
out = []
for s in REGISTER:
    fl = []
    for f in s["files"]:
        p = R / f
        if p.exists():
            fl.append(dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p), retrieved=dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d"), **(raster_info(p) if p.suffix == ".tif" else {})))
    s = {**s, "status": "have" if s["files"] and len(fl) == len(s["files"]) else ("partial" if fl else "missing"), "file_records": fl}; out.append(s)
Path("data").mkdir(exist_ok=True); Path("data/manifest.json").write_text(json.dumps(out, indent=1))
lines = ["# Data manifest", "", f"Generated by `python a0_manifest.py` on {dt.date.today()}. Licences marked VERIFY are unconfirmed, so those sources are research-only.", "",
         "| Source | Tier | Status | Licence | Resolution | Retrieved | Feeds | How to get |", "|---|---|---|---|---|---|---|---|"]
for s in out:
    rd = ", ".join(sorted({f["retrieved"] for f in s["file_records"]})) or "-"
    lines.append(f"| {s['name']} | {s['tier']} | **{s['status']}** | {s['licence']} | {s['resolution']} | {rd} | {s['feeds']} | `{s['fetch']}` |")
Path("docs").mkdir(exist_ok=True); Path("docs/DATA_MANIFEST.md").write_text("\n".join(lines) + "\n")
print("\n".join(l for l in lines[4:]))
print("\nhave:", sum(s["status"] == "have" for s in out), "partial:", sum(s["status"] == "partial" for s in out), "missing:", sum(s["status"] == "missing" for s in out))
