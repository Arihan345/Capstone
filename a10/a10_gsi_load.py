"""Parse GSI 'Probable Landslide Sites in Himachal Pradesh' (KMZ, 2021) into a GeoPackage. Polygons with attributes; no change to any model."""
import re, numpy as np, geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
s = open("data/raw/gsi_hp/probable_sites.kml", encoding="utf8", errors="ignore").read(); rows = []
for p in s.split("<Placemark")[1:]:
    d = {k.lower(): v.strip() for k, v in re.findall(r"<td>([A-Za-z_]+)</td>\s*<td>(.*?)</td>", p, flags=re.S)}; d["src_fid"] = d.pop("fid", None)
    polys = []
    for m in re.finditer(r"<outerBoundaryIs><LinearRing><coordinates>(.*?)</coordinates>", p, flags=re.S):
        c = np.array([[float(a) for a in t.split(",")[:2]] for t in m.group(1).split()])
        if len(c) >= 4: polys.append(Polygon(c))
    d["geometry"] = MultiPolygon(polys) if len(polys) > 1 else (polys[0] if polys else None); rows.append(d)
g = gpd.GeoDataFrame(rows, crs=4326).rename(columns={"geom": "landform"}); g = g[g.geometry.notna()].copy(); g["area_m2"] = g.to_crs(32643).area
for c in ("cent_x", "cent_y", "shape_leng"): g[c] = g[c].astype(float)
g.to_file("data/raw/gsi_hp/gsi_probable_sites.gpkg", driver="GPKG"); print(len(g), g.total_bounds)
for c in ["district", "lulc", "landform", "material_t", "landslide_", "data_type"]: print(g[c].value_counts().head(12).to_string(), "\n")
print(g.area_m2.describe().round(0).to_string())
