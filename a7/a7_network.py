"""A7: traffic proxy, detour and accessibility-loss cost for a new road, from the existing OSM road network.
What a new road gives users is the distance it saves over the existing network between its two ends; if it closes, traffic falls back to the existing network and pays that detour.
 detour_km = max(existing network distance between the ends - new road length, 0)        (an end with no existing connection counts as isolated: ISOLATION_KM)
 traffic   = AADT PROXY = K_AADT x sqrt(P_A x P_B)   P = WorldPop population within 5 km of each end.   NOT a traffic count; PLACEHOLDER constant until real AADT arrives.
 closure resilience cost = closure events per year (from the A2 hazard-km x rho) x closure days per event x AADT x detour_km x cost per vehicle-km x PV
All rates are placeholders in the same relative units as A2."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
K_AADT, DAYS_PER_EVENT, COST_VKM, ISOLATION_KM, SNAP_FACTOR = 0.002, 3.0, 0.02, 60.0, 1.5
class Network:
    def __init__(self, net): self.net = net; self.tree = cKDTree(net.node_xy); self.cache = {}
    def snap(self, xy):
        d, i = self.tree.query(xy); return int(i), float(d)
    def existing_km(self, a_xy, b_xy):
        ia, da = self.snap(a_xy); ib, db = self.snap(b_xy); key = (ia, ib)
        if key not in self.cache:
            d = dijkstra(self.net.G, directed=False, indices=ia)[ib]; self.cache[key] = d
        d = self.cache[key]
        if not np.isfinite(d): return ISOLATION_KM, True
        return float((d + SNAP_FACTOR * (da + db)) / 1000), False
def people_near(pop30, transform, xy, radius_cells=167):
    c = int((xy[0] - transform.c) / 30); r = int((transform.f - xy[1]) / 30); H, W = pop30.shape; r0, r1, c0, c1 = max(r - radius_cells, 0), min(r + radius_cells + 1, H), max(c - radius_cells, 0), min(c + radius_cells + 1, W)
    yy, xx = np.ogrid[r0:r1, c0:c1]; m = (yy - r) ** 2 + (xx - c) ** 2 <= radius_cells ** 2; return float(pop30[r0:r1, c0:c1][m].sum())
def assess(netw, pop30, transform, path_xy, length_km, events_per_year, pv):
    a, b = np.asarray(path_xy[0]), np.asarray(path_xy[-1]); ex_km, isolated = netw.existing_km(a, b); pa, pb = people_near(pop30, transform, a), people_near(pop30, transform, b)
    aadt = K_AADT * np.sqrt(max(pa, 1) * max(pb, 1)); detour = max(ex_km - length_km, 0.0); saving = max(ex_km - length_km, 0.0)
    closure_cost = events_per_year * DAYS_PER_EVENT * aadt * detour * COST_VKM * pv
    return dict(existing_km=ex_km, isolated_end=bool(isolated), detour_km=detour, aadt_proxy=aadt, pop_end_a=pa, pop_end_b=pb, closure_detour_cost=closure_cost, distance_saving_km=saving)
