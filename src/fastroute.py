"""Fast least-cost routing: vectorised edge costs + scipy's C Dijkstra, on a window around each start/goal.

Differences from pathfind.dijkstra (kept for the original pipeline):
 - 8 or 16 neighbours (16 adds knight moves, giving smoother, more road-like headings)
 - route on a smoothed DEM (the 30 m DSM has canopy/building noise)
 - steep cells and steps are *penalised* instead of forbidden, so a real road that crosses a noisy patch stays routable
All terms are relative units, not rupees."""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

RES = 30.0
N8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
N16 = N8 + [(-2,-1),(-2,1),(2,-1),(2,1),(-1,-2),(1,-2),(-1,2),(1,2)]

DEFAULT = dict(w_slope=0.5, w_lsm=0.5, w_ridge=0.0, w_valley=0.0, w_stream=0.0, w_relief=0.0, w_len=0.0,
               grade_w=6.0, soft_grade=0.06, hard_grade=0.25, hard_w=40.0, earth_w=0.5,
               cross_pen=3.0, slope_cut=30.0, slope_w=0.2, smooth=3, nbrs=8)

def _norm(a):
    lo, hi = np.nanmin(a), np.nanmax(a); return (a - lo) / (hi - lo + 1e-9)

class Layers:
    """Pre-computed, parameter-independent rasters."""
    def __init__(self, L):
        self.raw = L["dem_f"]; self.slope = L["slope"]; self.lsm = L["lsm"]; self.stream = L["stream"]
        self.transform = L["transform"]
        self.constr = _norm(np.exp(np.clip(self.slope, 0, 60) / 30.0))
        t = L["tpi"]; self.ridge = np.clip(t, 0, None) / (np.percentile(np.clip(t, 0, None), 99) + 1e-9)
        self.valley = np.clip(-t, 0, None) / (np.percentile(np.clip(-t, 0, None), 99) + 1e-9)
        self.ridge, self.valley = np.clip(self.ridge, 0, 1), np.clip(self.valley, 0, 1)
        self.near_stream = np.exp(-L["dist_stream"] / 200.0)
        self.relief = _norm(L["relief"])
        self._dem = {}
    def dem(self, smooth):
        if smooth not in self._dem:
            self._dem[smooth] = self.raw if smooth <= 1 else ndi.uniform_filter(self.raw, size=smooth)
        return self._dem[smooth]
    def rc(self, x, y):
        c, r = ~self.transform * (x, y); return int(r), int(c)
    def xy(self, r, c):
        return self.transform * (c + .5, r + .5)

def route(Ly, start, goal, p=None, margin=70):
    """start/goal = (row, col). Returns list of (row, col) nodes (knight moves leave gaps) or None."""
    P = {**DEFAULT, **(p or {})}
    r0, r1 = max(min(start[0], goal[0]) - margin, 0), min(max(start[0], goal[0]) + margin + 1, Ly.raw.shape[0])
    c0, c1 = max(min(start[1], goal[1]) - margin, 0), min(max(start[1], goal[1]) + margin + 1, Ly.raw.shape[1])
    sl = (slice(r0, r1), slice(c0, c1))
    H, W = r1 - r0, c1 - c0
    z = Ly.dem(int(P["smooth"]))[sl].astype("float64")
    slope = Ly.slope[sl]; ts = np.tan(np.radians(slope))
    cell = (P["w_slope"] * Ly.constr[sl] + P["w_lsm"] * Ly.lsm[sl] + P["w_ridge"] * Ly.ridge[sl] +
            P["w_valley"] * Ly.valley[sl] + P["w_stream"] * Ly.near_stream[sl] + P["w_relief"] * Ly.relief[sl] + P["w_len"] + 1e-3)
    cell = cell + P["slope_w"] * np.clip(slope - P["slope_cut"], 0, None) / 10.0   # steep cells penalised, not blocked
    stream = Ly.stream[sl]
    idx = np.arange(H * W).reshape(H, W)
    rows, cols, data = [], [], []
    for dy, dx in (N16 if P["nbrs"] == 16 else N8):
        ys, ye = max(0, -dy), H - max(0, dy); xs, xe = max(0, -dx), W - max(0, dx)
        if ye <= ys or xe <= xs: continue
        u = (slice(ys, ye), slice(xs, xe)); v = (slice(ys + dy, ye + dy), slice(xs + dx, xe + dx))
        dist_c = np.hypot(dy, dx); step = dist_c * RES
        g = np.abs(z[v] - z[u]) / step
        pen = P["grade_w"] * np.clip(g - P["soft_grade"], 0, None) + P["hard_w"] * np.clip(g - P["hard_grade"], 0, None)
        tsm = 0.5 * (ts[u] + ts[v])
        pen = pen + P["earth_w"] * np.sqrt(np.clip(tsm * tsm - g * g, 0, None))
        w = (0.5 * (cell[u] + cell[v]) + pen) * dist_c + P["cross_pen"] * (stream[v] & ~stream[u])
        rows.append(idx[u].ravel()); cols.append(idx[v].ravel()); data.append(w.ravel())
    A = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, H * W))
    s = (start[0] - r0) * W + (start[1] - c0); t = (goal[0] - r0) * W + (goal[1] - c0)
    d, pred = dijkstra(A, directed=True, indices=s, return_predecessors=True)
    if not np.isfinite(d[t]): return None
    path, u = [t], t
    while u != s: u = pred[u]; path.append(u)
    return [(r0 + n // W, c0 + n % W) for n in path[::-1]]

def densify(xy, step=15.0):
    xy = np.asarray(xy, float); out = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(int(np.hypot(*(b - a)) // step), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)

def f1_corridor(pred_xy, real_xy, tol=150.0):
    """Corridor agreement: precision = share of predicted route within tol of the real road,
    recall = share of the real road within tol of the predicted route."""
    from scipy.spatial import cKDTree
    a, b = densify(pred_xy), densify(real_xy)
    prec = float((cKDTree(b).query(a)[0] <= tol).mean()); rec = float((cKDTree(a).query(b)[0] <= tol).mean())
    return prec, rec, (0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
