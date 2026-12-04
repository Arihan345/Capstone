"""Dijkstra least-cost path on a raster, 8-connected, with a road-grade constraint.

Cell cost says how bad a place is; the grade rule says how bad a *step* is. A road cannot climb
straight up a slope, so steps steeper than `max_grade` (cliff-like, 25%) are forbidden and steps above `soft_grade`
(6%, IRC hill-road ruling gradient) are penalised. A hard cap near 10% is not usable at 30 m: DEM noise
makes single-cell grades spiky, so the real grade is judged over a 150 m window in alignments.metrics. This is what forces the route to wind along contours (switchbacks)."""
import heapq, numpy as np

_N = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def dijkstra(cost, start, goal, dem=None, res=30.0, max_grade=0.25, soft_grade=0.06, grade_weight=6.0,
             tan_slope=None, earth_weight=0.0, stream=None, crossing_penalty=0.0, reuse=None, reuse_factor=1.0):
    """Extra terms (all optional, relative units):
    - earth_weight * cross-slope: cross = sqrt(max(tan_slope^2 - grade^2, 0)), the slope component perpendicular to the
      step. A road cut across a steep side-slope needs more cut/fill; this is a proxy, not a volume.
    - crossing_penalty: added once when a step enters a stream cell (a bridge/culvert), so gullies are crossable but not free.
    - reuse (bool raster) with reuse_factor<1: cheaper to follow an existing road."""
    h, w = cost.shape
    dist = np.full(cost.shape, np.inf); dist[start] = 0
    prev, pq = {}, [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal: break
        if d > dist[u]: continue
        for dy, dx in _N:
            v = (u[0]+dy, u[1]+dx)
            if not (0 <= v[0] < h and 0 <= v[1] < w) or not np.isfinite(cost[v]): continue
            step = np.hypot(dy, dx)
            extra = 0.0; g = 0.0
            if dem is not None:
                g = abs(dem[v] - dem[u]) / (step * res)
                if g > max_grade: continue
                if g > soft_grade: extra = grade_weight * (g - soft_grade)
            if tan_slope is not None and earth_weight:
                ts = 0.5 * (tan_slope[u] + tan_slope[v])
                extra += earth_weight * np.sqrt(max(ts * ts - g * g, 0.0))
            base = 0.5 * (cost[u] + cost[v])
            if reuse is not None and reuse[v]: base *= reuse_factor
            nd = d + (base + extra) * step
            if stream is not None and crossing_penalty and stream[v] and not stream[u]: nd += crossing_penalty
            if nd < dist[v]: dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
    if goal not in prev and goal != start: return None, np.inf
    path, u = [goal], goal
    while u in prev: u = prev[u]; path.append(u)
    return path[::-1], dist[goal]

def path_to_xy(path, transform):
    return [transform * (c + .5, r + .5) for r, c in path]
