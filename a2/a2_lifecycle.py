"""A2: lifecycle-risk cost of an alignment, in RELATIVE units, with Monte Carlo uncertainty.

NPV(path) = build + maintenance + expected landslide repair + expected closure cost + user cost
  build       = cBase*km + cEarth*earthwork_index + cStruct*stream_crossings + cGrade*grade_excess_km + cHard*hard_excess_km
  maintenance = mAnn*km*PV
  events/year = rho * sum_i( p_i * step_km_i )              p_i = landslide probability at path cell i (static map, optionally rain-shifted by A3)
  repair      = events*PV*rEv          closure = rho*sum(p*E*step_km)*PV*cClose       E = exposure weight from a2_exposure (1 where no data)
  user        = cUser*(km + kUserGrade*grade_excess_km)*PV*traffic
All rates below are PLACEHOLDERS in relative units. They are NOT PWD rates. Replace them with schedule-of-rates values when Dr. Chopra supplies them;
until then only RATIOS between alignments are meaningful, and conclusions are tested over a Monte Carlo range of the rates."""
import numpy as np
from scipy import ndimage as ndi
RES = 30.0; KM = RES / 1000
RATES = dict(cBase=10.0, cEarth=40.0, cStruct=5.0, cGrade=150.0, cHard=1500.0, mAnn=0.2, rho=0.1, rEv=3.0, cClose=1.0, cUser=0.05, kUserGrade=5.0, traffic=1.0, disc=0.08, years=30)
SOFT, HARD = 0.06, 0.25        # grade thresholds, as in the baseline router; project choices, to be replaced by the IRC clause

def pv_factor(r, T): return float(T) if r <= 0 else (1 - (1 + r) ** -T) / r

def resample(xy, step=RES):
    xy = np.asarray(xy, float); seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < step: return xy[[0, -1]]
    t = np.append(np.arange(0, s[-1], step), s[-1]); return np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]

def path_metrics(Ly, xy, p, expo=None):
    """Geometry and hazard quantities of one path given as UTM xy. Same 30 m sampling for every path, real roads included, so comparisons are like for like.
    p: probability raster (static or rain-shifted). expo: exposure-weight raster E >= 1 or None."""
    pts = resample(xy); c = np.clip(((pts[:, 0] - Ly.transform.c) / RES).astype(int), 0, Ly.raw.shape[1] - 1); r = np.clip(((Ly.transform.f - pts[:, 1]) / RES).astype(int), 0, Ly.raw.shape[0] - 1)
    step = np.hypot(*np.diff(pts, axis=0).T); step = np.maximum(step, 1e-6); z = Ly.raw[r, c]; g = np.abs(np.diff(z)) / step
    t = np.tan(np.radians(Ly.slope[r[1:], c[1:]])); earth = (np.sqrt(np.maximum(t ** 2 - g ** 2, 0)) * step).sum() / 1000
    st = Ly.stream[r, c]; cross = int(((st[1:]) & (~st[:-1])).sum()); pp = p[r[1:], c[1:]]; E = np.ones_like(pp) if expo is None else expo[r[1:], c[1:]]
    return dict(length_km=float(step.sum() / 1000), earthwork_index=float(earth), stream_crossings=cross, grade_excess_km=float((np.maximum(g - SOFT, 0) * step).sum() / 1000),
                hard_excess_km=float((np.maximum(g - HARD, 0) * step).sum() / 1000), hz_km=float((pp * step / 1000).sum()), hz_expo_km=float((pp * E * step / 1000).sum()), mean_p=float(pp.mean()),
                km_p_gt_half=float(step[pp > 0.5].sum() / 1000))

def lifecycle(m, R=None, rho_scale=1.0):
    R = {**RATES, **(R or {})}; pv = pv_factor(R["disc"], R["years"]); ev = R["rho"] * rho_scale * m["hz_km"]
    build = R["cBase"] * m["length_km"] + R["cEarth"] * m["earthwork_index"] + R["cStruct"] * m["stream_crossings"] + R["cGrade"] * m["grade_excess_km"] + R["cHard"] * m["hard_excess_km"]
    maint = R["mAnn"] * m["length_km"] * pv; repair = ev * pv * R["rEv"]
    closure = R["rho"] * rho_scale * m["hz_expo_km"] * pv * R["cClose"]
    user = R["cUser"] * (m["length_km"] + R["kUserGrade"] * m["grade_excess_km"]) * pv * R["traffic"]
    return dict(build=build, maint=maint, repair=repair, closure=closure, user=user, total=build + maint + repair + closure + user, events_per_year=ev)

def monte_carlo(metrics, R=None, n=2000, seed=0, sigma=0.3):
    """Totals for every path under the SAME random draws of the rates (common random numbers), so differences between paths are paired.
    Rates vary log-normally (sd 0.3 in log); rho (hazard to event conversion) is log-uniform over x0.25..x4; the discount rate is uniform 4..12 percent.
    These ranges are placeholders and are stated in every output that uses them. Returns array (n, len(metrics))."""
    R0 = {**RATES, **(R or {})}; rng = np.random.default_rng(seed); out = np.zeros((n, len(metrics)))
    keys = ["cBase", "cEarth", "cStruct", "cGrade", "cHard", "mAnn", "rEv", "cClose", "cUser"]
    for i in range(n):
        Ri = {**R0, **{k: R0[k] * float(np.exp(rng.normal(0, sigma))) for k in keys}}; Ri["disc"] = float(rng.uniform(0.04, 0.12)); scale = float(np.exp(rng.uniform(np.log(0.25), np.log(4))))
        for j, m in enumerate(metrics): out[i, j] = lifecycle(m, Ri, scale)["total"]
    return out

def lifecycle_cell(p, R=None, expo=None):
    """Per-cell lifecycle cost for the router, in the same relative units: building+maintenance+user cost per cell plus expected repair and closure."""
    R = {**RATES, **(R or {})}; pv = pv_factor(R["disc"], R["years"]); E = 1.0 if expo is None else expo
    base = KM * (R["cBase"] + R["mAnn"] * pv + R["cUser"] * pv * R["traffic"])
    return (base + KM * R["rho"] * pv * p * (R["rEv"] + R["cClose"] * E)).astype("float32")

def lifecycle_router_params(R=None):
    R = {**RATES, **(R or {})}; pv = pv_factor(R["disc"], R["years"])
    return dict(grade_w=KM * (R["cGrade"] + R["cUser"] * R["kUserGrade"] * pv * R["traffic"]), soft_grade=SOFT, hard_grade=HARD, hard_w=KM * R["cHard"], earth_w=KM * R["cEarth"], cross_pen=R["cStruct"], smooth=1)
