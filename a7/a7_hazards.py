"""A7: hazards and construction constraints beyond landslide susceptibility, scored along one alignment (screening level; every threshold and rate is a PLACEHOLDER).
 Snow / avalanche  months of snow cover ~ clip((elevation - 1800) / 350, 0, 8); avalanche start zones are non-forest cells of slope 28-55 degrees above 2600 m; a path is exposed where more than 20 percent of the cells
                   within 150 m are start zones and the path is above 2300 m. Terrain only; no snow-cover or avalanche-path data.
 Rockfall          exposed where more than 25 percent of the cells within 100 m are steeper than 45 degrees and the path cell itself is steeper than 25 degrees. Terrain only; no rock-mass or block-size data.
 Retaining walls   km where the cross-slope (the slope component across the road, as in A2's earthwork index) exceeds 35 degrees.
 Seismic           distance to the nearest mapped active fault (GEM Global Active Faults, HimaTibetMap layer; sparse in Himachal, the Main Boundary Thrust is not in the extract). All of the study area lies in IS 1893 zone V, so the
                   zone itself does not separate alignments; the fault distance is context only and is NOT priced.
 Glacial lakes     not included: no inventory was available to the sandbox.
 Construction      workable months per year ~ 12 - snow months at the highest point of the path - 2 (monsoon), at least 1.
Costs added to A7's cost objective (relative units): walls cWall per km, avalanche protection cAva per km exposed, rockfall protection cRock per km exposed. The risk objective gains 0.5 per km of avalanche or rockfall exposure."""
import json, numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
C_WALL, C_AVA, C_ROCK, RISK_PER_KM = 30.0, 60.0, 25.0, 0.5
def snow_months(z): return np.clip((z - 1800.0) / 350.0, 0, 8)
class Hazards:
    def __init__(self, Ly, faults="data/raw/gem_faults_hp.json"):
        z = Ly.raw.astype("float64"); sl = Ly.slope; tree = getattr(Ly, "lc", None) == 10
        start = ((sl >= 28) & (sl <= 55) & (z > 2600) & ~tree).astype("float32"); self.ava = ndi.uniform_filter(start, 5); self.rock = ndi.uniform_filter((sl > 45).astype("float32"), 7)
        self.Ly = Ly; self.tree = None
        try:
            from shapely.geometry import shape; from pyproj import Transformer; from src import config as Cf
            t = Transformer.from_crs("EPSG:4326", Cf.CRS, always_xy=True); pts = []
            for f in json.load(open(faults))["features"]:
                g = shape(f["geometry"]); parts = list(g.geoms) if hasattr(g, "geoms") else [g]
                for p in parts:
                    L = p.length; n = max(int(L / 0.002), 2)
                    for k in range(n + 1):
                        q = p.interpolate(k / n, normalized=True); pts.append(t.transform(q.x, q.y))
            self.fault = cKDTree(np.array(pts)) if pts else None
        except Exception: self.fault = None
    def assess(self, pts, m_earth=None):
        Ly = self.Ly; c = np.clip(((pts[:, 0] - Ly.transform.c) / 30).astype(int), 0, Ly.raw.shape[1] - 1); r = np.clip(((Ly.transform.f - pts[:, 1]) / 30).astype(int), 0, Ly.raw.shape[0] - 1)
        z = Ly.raw[r, c].astype(float); sl = Ly.slope[r, c]; step = np.maximum(np.hypot(*np.diff(pts, axis=0).T), 1e-6); km = np.r_[step, step[-1:]] / 1000
        g = np.r_[np.abs(np.diff(z)) / step, 0.0]; cross = np.degrees(np.arctan(np.sqrt(np.maximum(np.tan(np.radians(sl)) ** 2 - g ** 2, 0))))
        ava = (self.ava[r, c] > 0.2) & (z > 2300); rock = (self.rock[r, c] > 0.25) & (sl > 25); wall = cross > 35
        out = dict(avalanche_km=float(km[ava].sum()), rockfall_km=float(km[rock].sum()), retaining_wall_km=float(km[wall].sum()), max_elev_m=float(z.max()), snow_months_max=float(snow_months(z.max())),
                   construction_months=float(max(12 - snow_months(z.max()) - 2, 1)), fault_km_min=float(self.fault.query(pts)[0].min() / 1000) if self.fault is not None else None)
        cost = C_WALL * out["retaining_wall_km"] + C_AVA * out["avalanche_km"] + C_ROCK * out["rockfall_km"]; risk = RISK_PER_KM * (out["avalanche_km"] + out["rockfall_km"])
        out["hazard_cost"] = float(cost); return out, float(cost), float(risk)
