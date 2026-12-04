"""Build the common 30 m grid and resample any raster onto it."""
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from .config import BBOX_WGS84, CRS, RES

def make_grid():
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", CRS, *BBOX_WGS84)
    w, h = int((maxx - minx) / RES), int((maxy - miny) / RES)
    return from_origin(minx, maxy, RES, RES), h, w

def onto_grid(path, categorical=False):
    """Read a raster and resample it onto the common grid. Returns (array, transform)."""
    tr, h, w = make_grid()
    out = np.full((h, w), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=tr, dst_crs=CRS,
                  resampling=Resampling.nearest if categorical else Resampling.bilinear)
    return out, tr


MARGIN = 170   # cells (~5 km); flow-based features need the catchment that lies outside the study box

def onto_grid_buffered(path, margin=MARGIN):
    """Like onto_grid, but on a grid grown by `margin` cells on every side. Returns (array, transform)."""
    tr, h, w = make_grid()
    tr2 = from_origin(tr.c - margin * RES, tr.f + margin * RES, RES, RES)
    out = np.full((h + 2 * margin, w + 2 * margin), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=tr2, dst_crs=CRS, resampling=Resampling.bilinear)
    return out, tr2
