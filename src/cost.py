"""Weighted cost surface for the path search."""
import numpy as np

def norm(a):
    lo, hi = np.nanmin(a), np.nanmax(a)
    return np.zeros_like(a) if hi == lo else (a - lo) / (hi - lo)

def build(slope, lsm, landuse_cost, w=(0.4, 0.4, 0.2), max_slope=30.0, blocked=None):
    """w = (construction, landslide, environment). Cells above max_slope or in `blocked` get inf."""
    construction = norm(np.exp(np.clip(slope, 0, 60) / 30.0))
    c = w[0] * construction + w[1] * lsm + w[2] * norm(landuse_cost) + 1e-3
    c[slope > max_slope] = np.inf
    if blocked is not None: c[blocked] = np.inf
    return c.astype("float32")
