"""A7 stage 2: refine an alignment found on the 30 m grid into a smoother, buildable centreline with CMA-ES.
The stage-1 path is a staircase of grid cells. Stage 2 moves it sideways (at most MAX_DEV metres, end points fixed) using K control offsets joined by a cubic spline, and minimises
   surface cost along the line (the same weighted cell cost the router used) + 2 x development length (extra road a climb needs, a7_geometry) + a penalty for bends tighter than the ruling radius.
CMA-ES is used because the objective is not differentiable (it samples a raster and counts development length). The refined line is then scored by the full evaluator (Twin.evaluate_path), so it is judged on all six objectives, not on the surrogate.
Limits: the surrogate cost is a PLACEHOLDER-weighted cost surface; the 30 m DEM cannot resolve hairpins; a refined line may differ from the stage-1 line by up to MAX_DEV metres, so its terrain features are re-read, not assumed."""
import numpy as np, cma
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
import a7_geometry as GE
MAX_DEV, K, DSM = 120.0, 10, 30.0

def _frame(xy):
    pts, _ = GE._resample(xy, DSM); t = np.gradient(pts, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; return pts, np.c_[-t[:, 1], t[:, 0]]
def build(pts, nrm, o):
    n = len(pts); st = np.linspace(0, n - 1, K + 2); off = CubicSpline(st, np.r_[0, o, 0] * MAX_DEV, bc_type="natural")(np.arange(n)); return pts + nrm * off[:, None]
def _samp(Ly, A, pts):
    t = Ly.transform; col = (pts[:, 0] - t.c) / 30.0 - 0.5; row = (t.f - pts[:, 1]) / 30.0 - 0.5
    return ndi.map_coordinates(A, [np.clip(row, 0, A.shape[0] - 1), np.clip(col, 0, A.shape[1] - 1)], order=1)
def objective(T, cost, line, bench):
    ds = np.hypot(*np.diff(line, axis=0).T); c = _samp(T.Ly, cost, line)[1:]; surf = float((c * ds / 30.0).sum())
    g, z, s = GE._grade(T.Ly, line); zd = z[0]; extra = 0.0; p = bench["p90"]
    for i in range(1, len(z)):
        step = s[i] - s[i - 1]; zd = np.clip(z[i], zd - p * step, zd + p * step); lag = z[i] - zd
        if abs(lag) > GE.CUT_MAX: extra += (abs(lag) - GE.CUT_MAX) / p; zd = z[i] - np.sign(lag) * GE.CUT_MAX
    R = GE.radius(line, ds=DSM) if False else GE.radius(line); bend = float(np.clip(1 - R / GE.R_RULING, 0, None).sum()) * DSM
    return surf + 2.0 * (extra / 30.0) * float(c.mean()) + 0.5 * bend / 30.0 * float(c.mean())
def refine(T, xy, x_weights, iters=60, seed=0):
    cost, _ = T.cell(x_weights); pts, nrm = _frame(xy); b = T.bench
    f = lambda o: objective(T, cost, build(pts, nrm, np.asarray(o)), b)
    es = cma.CMAEvolutionStrategy(np.zeros(K), 0.3, dict(bounds=[-1, 1], maxiter=iters, seed=seed + 1, verbose=-9, popsize=16))
    f0 = f(np.zeros(K)); es.optimize(f); o = es.result.xbest; best = build(pts, nrm, o) if es.result.fbest < f0 else build(pts, nrm, np.zeros(K))
    return best, dict(surrogate_before=float(f0), surrogate_after=float(min(es.result.fbest, f0)))
