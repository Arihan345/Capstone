"""A1: full routing metrics between a predicted path and a real road (both as UTM xy arrays)."""
import numpy as np
from scipy.spatial import cKDTree
from src import fastroute as fr

def resample(xy, step=100.0):
    xy = np.asarray(xy, float); seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < step: return xy[[0, -1]]
    t = np.arange(0, s[-1], step); return np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]

def frechet(a, b, n=60):
    """Discrete Frechet distance (m) on n points per curve."""
    ia = np.linspace(0, len(a) - 1, n).astype(int); ib = np.linspace(0, len(b) - 1, n).astype(int); a, b = a[ia], b[ib]
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]); c = np.full((n, n), np.inf); c[0, 0] = d[0, 0]
    for i in range(n):
        for j in range(n):
            if i == j == 0: continue
            c[i, j] = max(d[i, j], min(c[i - 1, j] if i else np.inf, c[i, j - 1] if j else np.inf, c[i - 1, j - 1] if i and j else np.inf))
    return float(c[-1, -1])

def length(xy): return float(np.hypot(*np.diff(np.asarray(xy, float), axis=0).T).sum())

def bends_per_km(xy, deg=45.0):
    p = resample(xy, 100.0)
    if len(p) < 3: return 0.0
    v = np.diff(p, axis=0); ang = np.degrees(np.abs(np.arctan2(v[1:, 1] * v[:-1, 0] - v[1:, 0] * v[:-1, 1], (v[1:] * v[:-1]).sum(1))))
    return float((ang > deg).sum() / (length(p) / 1000 + 1e-9))

def grade_stats(Ly, xy):
    """mean grade and share of length steeper than 10 percent, sampled every 30 m on the raw DEM."""
    p = resample(xy, 30.0); c = ((p[:, 0] - Ly.transform.c) / 30).astype(int); r = ((Ly.transform.f - p[:, 1]) / 30).astype(int)
    r = np.clip(r, 0, Ly.raw.shape[0] - 1); c = np.clip(c, 0, Ly.raw.shape[1] - 1); z = Ly.raw[r, c]
    g = np.abs(np.diff(z)) / 30.0
    return float(g.mean()) if len(g) else 0.0, float((g > 0.10).mean()) if len(g) else 0.0

def all_metrics(Ly, pred_xy, real_xy):
    p150, r150, f150 = fr.f1_corridor(pred_xy, real_xy, 150); _, _, f300 = fr.f1_corridor(pred_xy, real_xy, 300)
    a, b = resample(pred_xy, 100.0), resample(real_xy, 100.0)
    gp, sp = grade_stats(Ly, pred_xy); gr, sr = grade_stats(Ly, real_xy)
    return dict(prec150=p150, rec150=r150, f150=f150, f300=f300, len_ratio=length(pred_xy) / length(real_xy), frechet_m=frechet(a, b),
                bends_pred=bends_per_km(pred_xy), bends_real=bends_per_km(real_xy), grade_pred=gp, grade_real=gr, steep_pred=sp, steep_real=sr)
