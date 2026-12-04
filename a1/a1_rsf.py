"""A1: learn where real roads go (resource-selection function) and turn it into a route cost."""
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from affine import Affine
from src import fastroute as fr
LC_CODES = [10, 20, 30, 40, 50, 60, 80, 90]    # WorldCover: tree, shrub, grass, crop, built, bare, water, wetland

def load_layers(path="models/tile_layers.npz"):
    d = np.load(path); x0, y0 = float(d["x0"]), float(d["y0"])
    L = {k: d[k] for k in ["dem_f", "slope", "lsm", "tpi", "relief", "dist_stream", "stream"]}
    L["transform"] = Affine(30, 0, x0, 0, -30, y0)
    Ly = fr.Layers(L); Ly.lc = d["lc"]; Ly.has_lc = bool(d["lc"].any()); return Ly

def feats(Ly, rows, cols, use_lc, use_lsm=True):
    f = [Ly.slope[rows, cols] / 30] + ([Ly.lsm[rows, cols]] if use_lsm else []) + [Ly.near_stream[rows, cols], Ly.relief[rows, cols],
         Ly.ridge[rows, cols], Ly.valley[rows, cols]]
    if use_lc: f += [(Ly.lc[rows, cols] == k).astype("float32") for k in (LC_CODES if use_lc is True else use_lc)]
    return np.c_[tuple(f)].astype("float32")

def xy_to_rc(Ly, xy):
    c = ((xy[:, 0] - Ly.transform.c) / 30).astype(int); r = ((Ly.transform.f - xy[:, 1]) / 30).astype(int)
    ok = (r >= 0) & (r < Ly.raw.shape[0]) & (c >= 0) & (c < Ly.raw.shape[1]); return r[ok], c[ok]

def fit_rsf(Ly, road_xy, use_lc, use_lsm=True, n_avail=4, buffer_m=3000, seed=0, C=1.0):
    """Used = cells under real roads; available = random cells within buffer_m of a road."""
    rng = np.random.default_rng(seed); r, c = xy_to_rc(Ly, road_xy)
    cell = np.unique(r.astype(np.int64) * Ly.raw.shape[1] + c); r, c = cell // Ly.raw.shape[1], cell % Ly.raw.shape[1]
    if len(r) > 60000: k = rng.choice(len(r), 60000, replace=False); r, c = r[k], c[k]
    n = len(r) * n_avail; k = rng.integers(0, len(r), n); rad = buffer_m / 30
    ar = np.clip(r[k] + rng.uniform(-rad, rad, n).astype(int), 0, Ly.raw.shape[0] - 1)
    ac = np.clip(c[k] + rng.uniform(-rad, rad, n).astype(int), 0, Ly.raw.shape[1] - 1)
    X = np.vstack([feats(Ly, r, c, use_lc, use_lsm), feats(Ly, ar, ac, use_lc, use_lsm)]); y = np.r_[np.ones(len(r)), np.zeros(n)]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit((X - mu) / sd, y)
    return dict(mu=mu, sd=sd, coef=m.coef_[0], b=float(m.intercept_[0]), use_lc=use_lc, use_lsm=use_lsm, n_used=int(len(r)))

def rsf_cell(Ly, M, beta=1.0):
    """cost = exp(-beta * z), z = standardised linear score of road-likelihood (higher = road more likely). Row-chunked to save memory."""
    H, W = Ly.raw.shape; z = np.empty((H, W), "float32"); cols = np.arange(W)
    for r in range(0, H, 200):
        rr = np.repeat(np.arange(r, min(r + 200, H)), W); cc = np.tile(cols, min(200, H - r))
        z[r:r + 200] = (((feats(Ly, rr, cc, M["use_lc"], M.get("use_lsm", True)) - M["mu"]) / M["sd"]) @ M["coef"]).reshape(-1, W)
    z = (z - z.mean()) / (z.std() + 1e-9)
    return np.exp(-beta * z).astype("float32")

def describe(M):
    names = ["slope"] + (["landslide risk"] if M.get("use_lsm", True) else []) + ["near stream", "relief", "ridge", "valley"] + [f"landcover {k}" for k in (LC_CODES if M["use_lc"] is True else (M["use_lc"] or []))]
    return {n: round(float(v), 3) for n, v in zip(names, M["coef"])}

# ---- neural variant: same used/available sampling, small MLP instead of a linear score (a step towards a learned non-linear reward) ----
def fit_nrsf(Ly, road_xy, use_lc, use_lsm=True, n_avail=4, buffer_m=3000, seed=0, hidden=(32, 16)):
    from sklearn.neural_network import MLPClassifier
    rng = np.random.default_rng(seed); r, c = xy_to_rc(Ly, road_xy)
    cell = np.unique(r.astype(np.int64) * Ly.raw.shape[1] + c); r, c = cell // Ly.raw.shape[1], cell % Ly.raw.shape[1]
    if len(r) > 60000: k = rng.choice(len(r), 60000, replace=False); r, c = r[k], c[k]
    n = len(r) * n_avail; k = rng.integers(0, len(r), n); rad = buffer_m / 30
    ar = np.clip(r[k] + rng.uniform(-rad, rad, n).astype(int), 0, Ly.raw.shape[0] - 1); ac = np.clip(c[k] + rng.uniform(-rad, rad, n).astype(int), 0, Ly.raw.shape[1] - 1)
    X = np.vstack([feats(Ly, r, c, use_lc, use_lsm), feats(Ly, ar, ac, use_lc, use_lsm)]); y = np.r_[np.ones(len(r)), np.zeros(n)]
    mu, sd = X.mean(0), X.std(0) + 1e-6; w = np.where(y == 1, n / len(r), 1.0); w = w / w.mean()
    # MLPClassifier has no class_weight, so balance by resampling the used cells
    idx = np.r_[np.arange(len(y))[y == 0], rng.choice(np.where(y == 1)[0], int((y == 0).sum()), replace=True)]
    m = MLPClassifier(hidden, alpha=1e-3, early_stopping=True, max_iter=60, random_state=seed).fit((X[idx] - mu) / sd, y[idx])
    return dict(mu=mu, sd=sd, net=m, use_lc=use_lc, use_lsm=use_lsm, n_used=int(len(r)))

def nrsf_cell(Ly, M, beta=1.0):
    H, W = Ly.raw.shape; z = np.empty((H, W), "float32"); cols = np.arange(W)
    for r in range(0, H, 200):
        rr = np.repeat(np.arange(r, min(r + 200, H)), W); cc = np.tile(cols, min(200, H - r))
        p = np.clip(M["net"].predict_proba((feats(Ly, rr, cc, M["use_lc"], M.get("use_lsm", True)) - M["mu"]) / M["sd"])[:, 1], 1e-6, 1 - 1e-6)
        z[r:r + 200] = np.log(p / (1 - p)).reshape(-1, W)
    z = (z - z.mean()) / (z.std() + 1e-9); return np.exp(-beta * z).astype("float32")
