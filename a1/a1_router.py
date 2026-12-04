"""A1: fast route finder (numba) for any per-cell cost raster, plus the cell-cost builders for each method."""
import heapq, numpy as np
from numba import njit
from scipy import ndimage as ndi
from src import fastroute as fr

@njit(cache=True)
def _dijk(cell, z, ts, st, s, t, grade_w, soft, hard_g, hard_w, earth_w, cross, g_des, rf):
    H, W = cell.shape; INF = 1e30
    dist = np.full(H * W, INF); pred = np.full(H * W, -1, np.int64); done = np.zeros(H * W, np.bool_)
    dy = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dx = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    heap = [(0.0, np.int64(s))]; dist[s] = 0.0
    while len(heap) > 0:
        item = heapq.heappop(heap); d = item[0]; u = item[1]
        if done[u]: continue
        done[u] = True
        if u == t: break
        ur = u // W; uc = u - ur * W
        for k in range(8):
            vr = ur + dy[k]; vc = uc + dx[k]
            if vr < 0 or vr >= H or vc < 0 or vc >= W: continue
            v = vr * W + vc
            if done[v]: continue
            dc = 1.0 if (dy[k] == 0 or dx[k] == 0) else 1.4142135623730951
            g = abs(z[vr, vc] - z[ur, uc]) / (dc * 30.0)
            pen = grade_w * max(g - soft, 0.0) + hard_w * max(g - hard_g, 0.0)
            tsm = 0.5 * (ts[ur, uc] + ts[vr, vc]); pen += earth_w * np.sqrt(max(tsm * tsm - g * g, 0.0))
            dce = dc
            if g_des > 0.0:
                dce = max(dc, abs(z[vr, vc] - z[ur, uc]) / (g_des * 30.0))   # a road must lengthen to climb at design gradient
            if rf > 0.0:
                dce += rf * abs(z[vr, vc] - z[ur, uc]) / 30.0   # every metre climbed or descended costs rf metres of road
            w = (0.5 * (cell[ur, uc] + cell[vr, vc]) + pen) * dce
            if st[vr, vc] and not st[ur, uc]: w += cross
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd; pred[v] = u; heapq.heappush(heap, (nd, np.int64(v)))
    return dist[t], pred

def route(Ly, cell_full, start, goal, P, margin=60):
    """cell_full: per-cell cost raster for the whole grid (float32). Returns list of (row, col) or None."""
    H0, W0 = Ly.raw.shape
    r0, r1 = max(min(start[0], goal[0]) - margin, 0), min(max(start[0], goal[0]) + margin + 1, H0)
    c0, c1 = max(min(start[1], goal[1]) - margin, 0), min(max(start[1], goal[1]) + margin + 1, W0)
    sl = (slice(r0, r1), slice(c0, c1)); sm = int(P.get("smooth", 3))
    z = (Ly.raw[sl] if sm <= 1 else ndi.uniform_filter(Ly.raw[sl], size=sm)).astype("float64")
    ts = np.tan(np.radians(Ly.slope[sl])).astype("float64"); st = np.ascontiguousarray(Ly.stream[sl]); cell = np.ascontiguousarray(cell_full[sl], dtype="float64")
    s = (start[0] - r0) * (c1 - c0) + (start[1] - c0); t = (goal[0] - r0) * (c1 - c0) + (goal[1] - c0)
    d, pred = _dijk(cell, z, ts, st, s, t, P["grade_w"], P["soft_grade"], P["hard_grade"], P["hard_w"], P["earth_w"], P["cross_pen"], float(P.get("g_des", 0.0)), float(P.get("rf", 0.0)))
    if d >= 1e29: return None
    W = c1 - c0; path, u = [t], t
    while u != s: u = pred[u]; path.append(u)
    return [(r0 + n // W, c0 + n % W) for n in path[::-1]]

def linear_cell(Ly, P, sl=None):
    """Hand-set or calibrated linear cost (same formula as fastroute.route)."""
    sl = sl if sl is not None else (slice(None), slice(None))
    c = (P["w_slope"] * Ly.constr[sl] + P["w_lsm"] * Ly.lsm[sl] + P["w_ridge"] * Ly.ridge[sl] + P["w_valley"] * Ly.valley[sl] +
         P["w_stream"] * Ly.near_stream[sl] + P["w_relief"] * Ly.relief[sl] + P["w_len"] + 1e-3)
    return (c + P["slope_w"] * np.clip(Ly.slope[sl] - P["slope_cut"], 0, None) / 10.0).astype("float32")
