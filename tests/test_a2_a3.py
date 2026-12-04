"""Unit tests for A2 and A3 (run: python tests_a2_a3.py). Small, synthetic, no downloads."""
import sys, numpy as np, types
sys.path[:0] = ["a1", "a2", "a3", "."]
import a2_lifecycle as L, a3_rain as A
from affine import Affine
def stub(h=60, w=60, slope_deg=0.0):
    Ly = types.SimpleNamespace(); Ly.raw = np.zeros((h, w), "float32"); Ly.slope = np.full((h, w), slope_deg, "float32"); Ly.stream = np.zeros((h, w), bool); Ly.transform = Affine(30, 0, 0, 0, -30, h * 30); return Ly
# 1. present-value factor
assert abs(L.pv_factor(0.0, 30) - 30) < 1e-9 and abs(L.pv_factor(0.08, 30) - 11.2578) < 1e-3
# 2. a straight path on flat ground: lifecycle total equals the sum of per-cell lifecycle costs (router and evaluator agree)
Ly = stub(); p = np.full(Ly.raw.shape, 0.2, "float32"); xy = np.c_[np.arange(5, 50) * 30.0 + 15, np.full(45, 30 * 30.0)]
m = L.path_metrics(Ly, xy, p); tot = L.lifecycle(m)["total"]; cell = L.lifecycle_cell(p); n_steps = m["length_km"] / L.KM
assert abs(tot - cell[30, 10] * n_steps) / tot < 0.02, (tot, cell[30, 10] * n_steps)
# 3. more hazard means more cost, and no hazard means no repair or closure
m0 = L.path_metrics(Ly, xy, p * 0); assert L.lifecycle(m0)["repair"] == 0 and L.lifecycle(m)["total"] > L.lifecycle(m0)["total"]
# 4. a steeper path costs more to build (earthwork) and a stream crossing is counted
Ly2 = stub(slope_deg=25); m2 = L.path_metrics(Ly2, xy, p); assert m2["earthwork_index"] > m["earthwork_index"] == 0.0 or m2["earthwork_index"] > 0
Ly3 = stub(); Ly3.stream[30, 20:22] = True; assert L.path_metrics(Ly3, xy, p)["stream_crossings"] == 1
# 5. Monte Carlo uses common random numbers: identical paths get identical totals, and the longer path is dearer in every draw
mc = L.monte_carlo([m, m, L.path_metrics(Ly, np.c_[np.arange(5, 55) * 30.0 + 15, np.full(50, 900.0)], p)], n=200); assert np.allclose(mc[:, 0], mc[:, 1]) and (mc[:, 2] > mc[:, 0]).all()
# 6. A3 conditional logit recovers a planted effect and returns ~0 for noise
rng = np.random.default_rng(0); n, K, pdim = 600, 10, 3; Z = rng.normal(size=(n, K + 1, pdim)); beta = np.array([1.0, 0.0, -0.5])
s = Z @ beta; case = np.array([rng.choice(K + 1, p=np.exp(si - si.max()) / np.exp(si - si.max()).sum()) for si in s]); Zc = np.array([np.r_[z[c:c + 1], np.delete(z, c, 0)] for z, c in zip(Z, case)])
b = A._fit(Zc, l2=1e-3); assert np.allclose(b, beta, atol=0.25), b
auc, top = A.matched_scores(Zc, b); assert auc.mean() > 0.65
Zn = rng.normal(size=(n, K + 1, pdim)); bn = A._fit(Zn, l2=1e-3); assert np.abs(bn).max() < 0.2
# 7. coupling: a bigger storm gives a larger shift, the reference gives zero, and a disabled model leaves the map unchanged
rm = A.RainModel(mu=np.zeros(6), sd=np.ones(6), beta=np.array([0.5, 0.2, 0.2, 0.1, 0.0, 0.0]), x_ref=np.log1p(np.array([5, 2, 15, 40, 90, 200.0])))
ref = dict(d0=5, d1=2, s3=15, s7=40, s14=90, s30=200); storm = dict(d0=80, d1=40, s3=150, s7=250, s14=330, s30=500)
assert abs(rm.delta_logit(ref)) < 1e-9 and rm.delta_logit(storm) > 1.0
pp = np.array([0.01, 0.2, 0.9]); q = rm.apply(pp, rm.delta_logit(storm)); assert (q > pp).all() and (q < 1).all() and np.all(np.diff(q) > 0)
rm.enabled = False; assert rm.delta_logit(storm) == 0.0
print("all A2/A3 tests passed")
