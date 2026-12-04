"""A7: road geometry of one alignment: gradient classes, development length (switchbacks), curve radius and a stage-2 smoothed centreline.
Standards (IRC SP 48 / IRC 52 / IRC SP 84 hill roads, mountainous terrain, not snow-bound; as quoted in NPTEL and IRC summaries, to be checked against the codes before the report):
  gradient  ruling 5 percent, limiting 6, exceptional 7 (exceptional only for stretches up to 100 m, separated by gentler grade)
  curve     ruling minimum radius 20 m, absolute minimum 14 m (SP 20 rural roads); hairpin inner radius 14 m, hairpins at least 60 m apart
The 30 m DEM cannot resolve a hairpin, so this module does not draw hairpins. It asks a different question: if the ground line climbs faster than the limiting
gradient allows, how much extra road length (development) would the designer have to add, and roughly how many hairpins would that take?
Development: a design profile may follow the ground line but cannot climb faster than GL (limiting gradient). Where the ground runs ahead of the profile by more than CUT_MAX metres
(cut and fill the designer is willing to do), the road needs extra length (lag / GL), after which the profile is back within CUT_MAX of the ground.
Smoothing: the 8/16-neighbour path is a staircase; a Gaussian smoothing of the centreline (sigma grows until the 30 m-chord radius is at least the ruling minimum) gives the stage-2 line.
CALIBRATION. A 30 m surface model measures grade with noise (canopy, snapping of the road to the grid): over 90 m windows the real roads in this tile measure median 4.7, 75th percentile 8.3 and 90th percentile 13 percent,
so the 5/6/7 percent standards cannot be tested on this DEM, and applying them literally calls every real road infeasible. The primary geometry metrics therefore use the real-road benchmark (measured the same way on the same DEM):
development is computed against the real roads' 90th-percentile grade, and "steep km" counts length above the 75th and 90th percentiles. The standard-class kilometres are reported too (prefix std_) but are for context only.
Every rate is a PLACEHOLDER in A2's relative units."""
import numpy as np
from scipy import ndimage as ndi
G_RULING, G_LIMIT, G_EXC, EXC_MAX_M = 0.05, 0.06, 0.07, 100.0
R_RULING, R_ABS, R_HAIRPIN, HAIRPIN_SPACING = 20.0, 14.0, 14.0, 60.0
CUT_MAX, WIN_M, DS = 12.0, 90.0, 10.0
C_HAIRPIN = 3.0          # PLACEHOLDER: extra cost per hairpin (retaining walls, widening), relative units

def _resample(xy, ds=DS):
    xy = np.asarray(xy, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if s[-1] < ds: return xy[[0, -1]], np.array([0, s[-1]])
    t = np.append(np.arange(0, s[-1], ds), s[-1]); return np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])], t

def radius(pts, arc=30.0, ds=DS):
    """Radius of curvature at each point from the heading change over +-arc metres (m); large where straight."""
    k = max(int(round(arc / ds)), 1); n = len(pts); R = np.full(n, 1e6)
    if n < 2 * k + 1: return R
    a, b, c = pts[:-2 * k], pts[k:-k], pts[2 * k:]; v1, v2 = b - a, c - b
    ang = np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))); chord = np.hypot(*(c - a).T)
    R[k:-k] = np.where(ang > 1e-6, (np.hypot(*v1.T) + np.hypot(*v2.T)) / 2 / np.maximum(ang, 1e-6), 1e6); return R

def refine(xy, max_dev=45.0):
    """Stage-2 centreline: Gaussian-smooth the path (end points fixed), growing sigma until no 30 m-arc bend is tighter than the ruling radius or the line has moved max_dev metres."""
    pts, _ = _resample(xy); best = pts
    for sigma in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):       # in samples of DS metres
        sm = np.c_[ndi.gaussian_filter1d(pts[:, 0], sigma, mode="nearest"), ndi.gaussian_filter1d(pts[:, 1], sigma, mode="nearest")]; sm[0], sm[-1] = pts[0], pts[-1]
        if np.hypot(*(sm - pts).T).max() > max_dev: break
        best = sm
        if radius(best).min() >= R_RULING: break
    return best

def _z(Ly, pts):
    zs = getattr(Ly, "_z_geom", None)
    if zs is None: zs = Ly._z_geom = ndi.uniform_filter(Ly.raw.astype("float64"), 3)
    t = Ly.transform; col = (pts[:, 0] - t.c) / 30.0 - 0.5; row = (t.f - pts[:, 1]) / 30.0 - 0.5
    return ndi.map_coordinates(zs, [np.clip(row, 0, zs.shape[0] - 1), np.clip(col, 0, zs.shape[1] - 1)], order=1)

def _runs(mask):
    out, st = [], None
    for i, v in enumerate(mask):
        if v and st is None: st = i
        if not v and st is not None: out.append((st, i)); st = None
    if st is not None: out.append((st, len(mask)))
    return out

def benchmark(Ly, roads, n=60):
    """Grade percentiles of real roads measured the same way as candidates: dict(p50, p75, p90)."""
    allg = []
    for xy in roads[:n]:
        line = refine(xy); allg.append(_grade(Ly, line)[0])
    g = np.concatenate(allg); return dict(p50=float(np.percentile(g, 50)), p75=float(np.percentile(g, 75)), p90=float(np.percentile(g, 90)))

def _grade(Ly, line):
    z = _z(Ly, line); s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]; w = max(int(WIN_M / DS), 1); g = np.zeros(len(z))
    for i in range(len(z)):
        a, b = max(i - w // 2, 0), min(i + w // 2, len(z) - 1); g[i] = abs(z[b] - z[a]) / max(s[b] - s[a], 1e-6)
    return g, z, s

def assess(Ly, xy, rates=None, pv=1.0, bench=None):
    """Geometry of one alignment (UTM xy). Returns metrics, the refined centreline (UTM xy) and a cost add-on in A2's relative units."""
    rates = rates or {}; bench = bench or dict(p50=0.047, p75=0.083, p90=0.13); line = refine(xy); g, z, s = _grade(Ly, line)
    ds = np.diff(s, prepend=s[0]); ds[0] = ds[1] if len(ds) > 1 else 0
    km = lambda m: float(ds[m].sum() / 1000)
    exc_runs = [(a, b) for a, b in _runs(g > bench["p90"]) if s[min(b, len(s)) - 1] - s[a] > EXC_MAX_M]
    # development length: forward pass of a design profile limited to the limiting gradient
    zd = z[0]; extra = 0.0; n_reset = 0
    for i in range(1, len(z)):
        step = s[i] - s[i - 1]; zd = np.clip(z[i], zd - bench["p90"] * step, zd + bench["p90"] * step); lag = z[i] - zd
        if abs(lag) > CUT_MAX: extra += (abs(lag) - CUT_MAX) / bench["p90"]; zd = z[i] - np.sign(lag) * CUT_MAX; n_reset += 1
    Rr = radius(line); tight = Rr < R_RULING; hair = Rr < R_ABS
    n_hair = int(np.ceil(extra / (2 * HAIRPIN_SPACING))) if extra > 0 else 0
    R = {**dict(cBase=10.0, mAnn=0.2, cUser=0.05, traffic=1.0), **rates}
    per_km = R["cBase"] + R["mAnn"] * pv + R["cUser"] * pv * R["traffic"]; cost = per_km * extra / 1000 + C_HAIRPIN * n_hair
    return dict(refined_length_km=float(s[-1] / 1000), km_over_real_p75=km(g > bench["p75"]), km_over_real_p90=km(g > bench["p90"]), std_km_over_ruling=km(g > G_RULING), std_km_over_limiting=km(g > G_LIMIT), std_km_over_exceptional=km(g > G_EXC),
                long_steep_stretches=len(exc_runs), max_grade_pct=float(g.max() * 100), development_m=float(extra), hairpins_needed=n_hair, tight_curve_km=km(tight), min_radius_m=float(Rr.min()),
                geometry_cost=float(cost)), line, cost
