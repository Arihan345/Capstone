"""Learn the cost-surface parameters from real roads (random search + local refinement), with held-out testing.
Objective: mean corridor F1 at 150 m between the predicted route and the real road, same start/goal."""
import json, numpy as np
from pyproj import Transformer
from . import config as C, fastroute as fr

SPACE = {  # name: (low, high, kind)
    "w_slope": (0, 2, "lin"), "w_lsm": (0, 2, "lin"), "w_ridge": (0, 2, "lin"), "w_valley": (0, 2, "lin"),
    "w_stream": (0, 2, "lin"), "w_relief": (0, 2, "lin"), "w_len": (0, 1, "lin"),
    "grade_w": (0, 20, "lin"), "soft_grade": (0.04, 0.10, "lin"), "hard_grade": (0.2, 0.4, "lin"),
    "hard_w": (5, 80, "log"), "earth_w": (0, 3, "lin"), "cross_pen": (0, 10, "lin"),
    "smooth": ([1, 3, 5, 7], None, "cat"), "nbrs": ([8, 16], None, "cat")}

def load_roads(Ly, path="data/raw/ref_roads.json", fallback="data/raw/existing_road.geojson"):
    tf = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
    try:
        d = json.load(open(path)); items = {k: v["coords"] for k, v in d.items()}
    except FileNotFoundError:
        items = {"existing": json.load(open(fallback))["routes"][0]["geometry"]["coordinates"]}
    roads = {}
    for k, co in items.items():
        xy = np.array([tf.transform(*c[:2]) for c in co])
        roads[k] = dict(xy=xy, s=Ly.rc(*xy[0]), g=Ly.rc(*xy[-1]))
    return roads

def sample(rng):
    p = {}
    for k, (lo, hi, kind) in SPACE.items():
        p[k] = rng.choice(lo) if kind == "cat" else (float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if kind == "log" else float(rng.uniform(lo, hi)))
        if kind == "cat": p[k] = int(p[k])
    return p

def perturb(p, rng, scale=0.25):
    q = dict(p)
    for k, (lo, hi, kind) in SPACE.items():
        if rng.random() > 0.4: continue
        if kind == "cat": q[k] = int(rng.choice(lo))
        else: q[k] = float(np.clip(p[k] + rng.normal(0, scale * (hi - lo)), lo, hi))
    return q

def score(Ly, roads, p, tol=150.0):
    f = []
    for r in roads.values():
        path = fr.route(Ly, r["s"], r["g"], p)
        f.append(0.0 if path is None else fr.f1_corridor([Ly.xy(a, b) for a, b in path], r["xy"], tol)[2])
    return float(np.mean(f))

def search(Ly, roads, n_random=120, n_refine=120, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    best, bs = dict(fr.DEFAULT), score(Ly, roads, fr.DEFAULT)
    for i in range(n_random):
        p = sample(rng); s = score(Ly, roads, p)
        if s > bs: best, bs = p, s
    for i in range(n_refine):
        p = perturb(best, rng, 0.25 if i < n_refine // 2 else 0.1); s = score(Ly, roads, p)
        if s > bs: best, bs = p, s
        if verbose and i % 20 == 0: print("  refine", i, round(bs, 3), flush=True)
    return best, bs
