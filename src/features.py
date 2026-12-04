"""Terrain + hydrology features from the DEM and vector layers."""
import numpy as np
from scipy import ndimage as ndi
from rasterio.features import rasterize
from .config import RES

def slope_deg(dem):
    gy, gx = np.gradient(dem, RES)
    return np.degrees(np.arctan(np.hypot(gx, gy)))

def curvature(dem):
    gy, gx = np.gradient(dem, RES)
    gyy, _ = np.gradient(gy, RES)
    _, gxx = np.gradient(gx, RES)
    return gxx + gyy

def plan_profile_curvature(dem):
    """Plan (across-slope) and profile (down-slope) curvature, Zevenbergen-Thorne style from finite differences."""
    gy, gx = np.gradient(dem, RES)
    gyy, gyx = np.gradient(gy, RES)
    gxy, gxx = np.gradient(gx, RES)
    p = gx**2 + gy**2
    q = p + 1.0
    p_safe = np.where(p < 1e-10, np.nan, p)
    prof = (gxx*gx**2 + 2*gxy*gx*gy + gyy*gy**2) / (p_safe * np.sqrt(q**3))
    plan = (gxx*gy**2 - 2*gxy*gx*gy + gyy*gx**2) / np.sqrt(p_safe**3)
    return np.nan_to_num(plan), np.nan_to_num(prof)

def relative_relief(dem, size=17):
    """Local elevation range in a size x size window (17 cells = ~510 m)."""
    return ndi.maximum_filter(dem, size=size) - ndi.minimum_filter(dem, size=size)

def tpi(dem, size=17):
    """Topographic position: cell elevation minus window mean (+ ridge, - valley)."""
    return dem - ndi.uniform_filter(dem, size=size)

def tri(dem):
    """Terrain Ruggedness Index: mean abs difference to the 8 neighbours."""
    pad = np.pad(dem, 1, mode="edge")
    diffs = [np.abs(pad[1+dy:pad.shape[0]-1+dy, 1+dx:pad.shape[1]-1+dx] - dem)
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    return np.mean(diffs, axis=0)

def dist_to_lines(gdf, transform, shape):
    """Euclidean distance (m) from every cell to the nearest line feature."""
    mask = rasterize(((g, 1) for g in gdf.geometry), out_shape=shape,
                     transform=transform, fill=0, dtype="uint8")
    return ndi.distance_transform_edt(mask == 0) * RES

def drainage_density(river_gdf, transform, shape, radius_cells=17):
    """River length per unit area in a moving window (km/km2)."""
    mask = rasterize(((g, 1) for g in river_gdf.geometry), out_shape=shape,
                     transform=transform, fill=0, dtype="uint8").astype("float32")
    k = 2 * radius_cells + 1
    length_m = ndi.uniform_filter(mask, size=k) * (k * k) * RES
    area_m2 = (k * RES) ** 2
    return (length_m / 1000) / (area_m2 / 1e6)

def aspect_terms(dem):
    """Aspect as (sin, cos) so the circular variable is usable by trees. Flat cells -> 0."""
    gy, gx = np.gradient(dem, RES)
    asp = np.arctan2(-gx, gy)  # radians, 0 = north-facing slope direction
    flat = np.hypot(gx, gy) < 1e-6
    s, c = np.sin(asp), np.cos(asp)
    s[flat] = 0; c[flat] = 0
    return s, c

def flow_accumulation(dem):
    """D8 flow accumulation (cells). Process cells high->low, pass area to steepest-descent neighbour."""
    h, w = dem.shape
    z = np.nan_to_num(dem, nan=np.nanmax(dem) + 1000.0)
    acc = np.ones((h, w), dtype=np.float64)
    order = np.argsort(z, axis=None)[::-1]
    offs = [(-1,-1,1.4142),(-1,0,1.0),(-1,1,1.4142),(0,-1,1.0),(0,1,1.0),(1,-1,1.4142),(1,0,1.0),(1,1,1.4142)]
    zp = np.pad(z, 1, mode="edge")
    drops = np.stack([(z - zp[1+dy:h+1+dy, 1+dx:w+1+dx]) / d for dy, dx, d in offs])  # [8,H,W]
    best = drops.argmax(0); has = drops.max(0) > 0
    dy_arr = np.array([o[0] for o in offs]); dx_arr = np.array([o[1] for o in offs])
    for idx in order:
        r, c = divmod(idx, w)
        if not has[r, c]: continue
        k = best[r, c]; rr, cc = r + dy_arr[k], c + dx_arr[k]
        if 0 <= rr < h and 0 <= cc < w: acc[rr, cc] += acc[r, c]
    return acc

def twi(acc, slope):
    """Topographic Wetness Index ln(a / tan(b)); a = specific catchment area (m)."""
    tanb = np.tan(np.radians(np.clip(slope, 0.5, 80)))
    return np.log((acc * RES) / tanb)

def build_stack(dem, transform, rivers=None, lineaments=None, extra=None):
    """Return (stack[n,H,W], names). extra = {name: 2D array already on the grid}."""
    sl = slope_deg(dem)
    asp_s, asp_c = aspect_terms(dem)
    acc = flow_accumulation(dem)
    stream = acc > 500   # ~0.45 km2 contributing area
    f32 = lambda a: np.asarray(a, dtype="float32")   # keep every layer float32 as soon as it exists: the float64 dict peaked near 4 GB on a 3600 x 3600 tile
    pp = plan_profile_curvature(dem)
    layers = {"elevation": f32(dem), "slope": f32(sl), "curvature": f32(curvature(dem)), "tri": f32(tri(dem)),
              "aspect_sin": f32(asp_s), "aspect_cos": f32(asp_c), "flow_acc_log": f32(np.log1p(acc)),
              "twi": f32(twi(acc, sl)),
              "plan_curv": f32(pp[0]), "profile_curv": f32(pp[1]),
              "relief": f32(relative_relief(dem)), "tpi": f32(tpi(dem)), "spi_log": f32(np.log1p(acc * np.tan(np.radians(np.clip(sl, 0.5, 80))))), "dist_stream": f32(ndi.distance_transform_edt(~stream) * RES)}
    del pp, acc, stream, asp_s, asp_c
    if rivers is not None:
        layers["dist_river"] = dist_to_lines(rivers, transform, dem.shape)
        layers["drain_density"] = drainage_density(rivers, transform, dem.shape)
    if lineaments is not None:
        layers["dist_lineament"] = dist_to_lines(lineaments, transform, dem.shape)
    layers.update(extra or {})
    names = list(layers)
    return np.stack([layers[n] for n in names]).astype("float32"), names


def build_stack_buffered(path, margin=None, **kw):
    """Features computed on a buffered DEM, then cropped to the study box. Returns (dem, transform, stack, names).
    Cells near the box edge no longer lose the upstream area that lies outside it."""
    from . import grid
    from rasterio.transform import from_origin
    margin = grid.MARGIN if margin is None else margin
    big, tr2 = grid.onto_grid_buffered(path, margin)
    stack, names = build_stack(big, tr2, **kw)
    sl = (slice(None), slice(margin, -margin), slice(margin, -margin))
    tf = from_origin(tr2.c + margin * RES, tr2.f - margin * RES, RES, RES)
    return big[margin:-margin, margin:-margin], tf, stack[sl], names
