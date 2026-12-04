"""Existing road network (OpenStreetMap, Overpass JSON with `out geom`) -> least-length road path."""
import json
import numpy as np
import networkx as nx
from pyproj import Transformer
from scipy.spatial import cKDTree
from .config import CRS

def load_graph(path):
    """Build a graph whose nodes are (x, y) in the project CRS and edges are road segments."""
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    g = nx.Graph()
    data = json.load(open(path))
    lines = []   # each line = list of (lon, lat)
    if "routes" in data:                         # OSRM route response (geometries=geojson)
        lines.append([tuple(c[:2]) for c in data["routes"][0]["geometry"]["coordinates"]])
    elif "elements" in data:                     # Overpass JSON (out geom)
        for el in data["elements"]:
            if el.get("type") == "way" and "geometry" in el:
                lines.append([(p["lon"], p["lat"]) for p in el["geometry"]])
    else:                                        # GeoJSON (e.g. traced in geojson.io)
        feats = data["features"] if data.get("type") == "FeatureCollection" else [data]
        for f in feats:
            geom = f.get("geometry", f)
            if geom["type"] == "LineString": lines.append([tuple(c[:2]) for c in geom["coordinates"]])
            elif geom["type"] == "MultiLineString":
                lines += [[tuple(c[:2]) for c in part] for part in geom["coordinates"]]
    for line in lines:
        pts = [tuple(np.round(t.transform(lon, lat), 1)) for lon, lat in line]
        for a, b in zip(pts[:-1], pts[1:]):
            if a != b: g.add_edge(a, b, weight=float(np.hypot(a[0] - b[0], a[1] - b[1])))
    return g

def road_path(g, start_xy, goal_xy, max_snap_m=1500):
    """Shortest road path between the road nodes nearest to start/goal. Returns (xy list, snap distances)."""
    nodes = list(g.nodes); tree = cKDTree(np.array(nodes))
    (ds, i), (dg, j) = tree.query(start_xy), tree.query(goal_xy)
    if ds > max_snap_m or dg > max_snap_m:
        raise ValueError(f"Road network is {ds:.0f} m / {dg:.0f} m from start/goal: wrong area or too few road classes downloaded.")
    path = nx.shortest_path(g, nodes[i], nodes[j], weight="weight")
    return path, (float(ds), float(dg))

def to_cells(xy_path, transform, step_m=15.0):
    """Densify a projected polyline and snap to raster cells (row, col), dropping consecutive repeats."""
    pts = np.array(xy_path, float); out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.hypot(*(b - a)) // step_m), 1)
        for k in range(n):
            p = a + (b - a) * k / n
            c, r = ~transform * (p[0], p[1])
            cell = (int(r), int(c))
            if not out or out[-1] != cell: out.append(cell)
    c, r = ~transform * (pts[-1][0], pts[-1][1])
    if out[-1] != (int(r), int(c)): out.append((int(r), int(c)))
    return out

def overlap_share(route_xy, road_graph, within_m=150.0):
    """Share of a route's length lying within `within_m` of any existing road node/segment vertex."""
    nodes = np.array(list(road_graph.nodes))
    # densify the road so distance-to-vertex approximates distance-to-line
    dense = []
    for a, b in road_graph.edges:
        n = max(int(np.hypot(a[0] - b[0], a[1] - b[1]) // 25), 1)
        dense += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    tree = cKDTree(np.array(dense)); r = np.array(route_xy)
    d, _ = tree.query(r)
    seg = np.r_[np.hypot(*np.diff(r, axis=0).T), 0.0]
    return float(seg[d <= within_m].sum() / seg.sum())
