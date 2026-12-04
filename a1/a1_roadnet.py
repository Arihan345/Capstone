"""A1: turn the OpenStreetMap road download into a road network and sample real road trips (origin, destination, road path)."""
import json, numpy as np
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from src import config as C
ENGINEERED = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
LON_C, LAT_C = 76.5, 32.5                      # quadrant split of the tile
def quadrant(lon, lat): return (lat >= LAT_C) * 2 + (lon >= LON_C)    # 0 SW (contains the study area), 1 SE, 2 NW, 3 NE

class RoadNet:
    def __init__(self, path="data/raw/osm_roads_tile.json", classes=ENGINEERED):
        ways = [w for w in json.load(open(path)) if w["tags"].get("highway") in classes]
        tf = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
        pts, wid = [], []
        for i, w in enumerate(ways):
            a = np.array(w["coords"]); pts.append(a); wid += [i] * len(a)
        allp = np.vstack(pts); x, y = tf.transform(allp[:, 0], allp[:, 1]); xy = np.c_[x, y]
        key = np.round(xy).astype(np.int64); uniq, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
        self.ways, self.xy_all, self.lonlat_all, self.wid = ways, xy, allp, np.array(wid)
        self.node_xy = np.zeros((len(uniq), 2)); self.node_ll = np.zeros((len(uniq), 2))
        self.node_xy[inv] = xy; self.node_ll[inv] = allp
        a, b, off = [], [], 0
        for p in pts:
            ids = inv[off:off + len(p)]; a += ids[:-1].tolist(); b += ids[1:].tolist(); off += len(p)
        a, b = np.array(a), np.array(b); keep = a != b; a, b = a[keep], b[keep]
        L = np.hypot(*(self.node_xy[a] - self.node_xy[b]).T)
        n = len(uniq); self.G = csr_matrix((np.r_[L, L], (np.r_[a, b], np.r_[b, a])), shape=(n, n)); self.n = n
        self.quad = quadrant(self.node_ll[:, 0], self.node_ll[:, 1])
    def trips(self, n_trips, min_km=6, max_km=20, seed=0, quad=None, min_direct=0.55, bbox=None):
        """Random origin-destination pairs joined by the shortest path along real roads. All of the path stays in one quadrant."""
        rng = np.random.default_rng(seed); out, tries = [], 0
        cand = np.where(np.isin(self.quad, [quad] if quad is not None else [0, 1, 2, 3]))[0]
        inbox = np.ones(self.n, bool) if bbox is None else (self.node_ll[:, 0] >= bbox[0]) & (self.node_ll[:, 0] <= bbox[2]) & (self.node_ll[:, 1] >= bbox[1]) & (self.node_ll[:, 1] <= bbox[3])
        cand = cand[inbox[cand]]
        deg = np.diff(self.G.indptr); cand = cand[deg[cand] > 0]
        if len(cand) == 0: return []
        while len(out) < n_trips and tries < n_trips * 40:
            tries += 1; s = int(rng.choice(cand))
            d, pred = dijkstra(self.G, directed=False, indices=s, return_predecessors=True, limit=max_km * 1000)
            ok = np.where((d >= min_km * 1000) & (d <= max_km * 1000) & (self.quad == self.quad[s]) & inbox)[0]
            if len(ok) == 0: continue
            t = int(rng.choice(ok)); path = [t]
            while path[-1] != s: path.append(pred[path[-1]])
            path = path[::-1]
            if len(set(self.quad[path])) > 1 or not inbox[path].all(): continue
            xy = self.node_xy[path]
            if np.hypot(*(xy[-1] - xy[0])) / d[t] < min_direct: continue
            out.append(dict(quad=int(self.quad[s]), km=float(d[t] / 1000), xy=xy))
        return out
    def way_points(self, quads, step=30.0):
        """Points along every road whose nodes lie in the given quadrants (used cells for the road-preference model)."""
        res = []
        for i, w in enumerate(self.ways):
            m = self.wid == i; ll = self.lonlat_all[m]; xy = self.xy_all[m]
            if not np.isin(quadrant(ll[:, 0], ll[:, 1]), quads).all(): continue
            for a, b in zip(xy[:-1], xy[1:]):
                k = max(int(np.hypot(*(b - a)) // step), 1); res.append(a + (b - a) * (np.arange(k)[:, None] / k))
        return np.vstack(res) if res else np.zeros((0, 2))
