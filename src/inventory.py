"""Landslide inventory -> labelled training points."""
import numpy as np, geopandas as gpd
from shapely.geometry import Point
from .config import CRS

def load_positives(path):
    g = gpd.read_file(path).to_crs(CRS)
    g["geometry"] = g.geometry.representative_point()
    return g[["geometry"]].assign(label=1)

def from_csv(path, lon="longitude", lat="latitude"):
    import pandas as pd
    d = pd.read_csv(path)
    g = gpd.GeoDataFrame(d, geometry=[Point(x, y) for x, y in zip(d[lon], d[lat])], crs="EPSG:4326")
    return g.to_crs(CRS)[["geometry"]].assign(label=1)

def sample_negatives(pos, shape, transform, n, min_dist_m=200, seed=42, valid=None):
    """Random cells away from known landslides (and inside `valid` mask if given)."""
    rng = np.random.default_rng(seed)
    pts, tries = [], 0
    px = np.array([[p.x, p.y] for p in pos.geometry])
    while len(pts) < n and tries < n * 200:
        tries += 1
        r, c = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        if valid is not None and not valid[r, c]: continue
        x, y = transform * (c + .5, r + .5)
        if np.min(np.hypot(px[:, 0] - x, px[:, 1] - y)) > min_dist_m: pts.append(Point(x, y))
    return gpd.GeoDataFrame(geometry=pts, crs=CRS).assign(label=0)

def sample_stack(stack, transform, pts):
    from rasterio.transform import rowcol
    rows, cols = rowcol(transform, [p.x for p in pts.geometry], [p.y for p in pts.geometry])
    rows, cols = np.clip(rows, 0, stack.shape[1]-1), np.clip(cols, 0, stack.shape[2]-1)
    return stack[:, rows, cols].T
