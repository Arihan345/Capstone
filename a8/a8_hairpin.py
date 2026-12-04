"""A8 item 3: hairpin plan for the stretches of a route that are too steep for the design gradient.
A road cannot climb faster than its design gradient g, so a stretch with gain G (m of ascent, or descent) needs at least G/g of length. Where the route is shorter, the shortfall must be built
as switchbacks. For each such stretch this module finds the smallest number of hairpins n such that every leg stays within the design gradient and within the hillside width S_max, then checks the IRC:52-2019 rules:
  hairpin inner radius >= 14 m, transition 15 m each end, gradient on the hairpin <= 2.5%, >= 60 m between successive hairpins (cl. 6.10.1-6.10.2), and avoid a series of hairpins on one face (cl. 5.1.4: flag n > 3).
Hairpin segment length La = pi*(R_in + W/2) + 2*15 m, with W = 7.5 m, taken at 2.5% gradient. Legs: (n+1) legs, each at most the design gradient g.   Stretch length  L = (G - 0.025 n La)/g + n La   (>= the original length).
This is a DESIGN-LEVEL plan (counts, added length, spacing checks, cost, location along the route), not a drawn layout on the ground. Cost uses reference-class rates (a8_cost.py), not HP PWD rates.
Reference: IRC:52-2019 cl. 5.1.4, 6.9.1.3 (Table 6.12), 6.10; Ciampa and Olita, Infrastructures 7(9):112 (2022); ASCE J. Transp. Eng. 116(5), 1990."""
import numpy as np
from scipy import ndimage as ndi
HP = dict(g=0.06, g_hp=0.025, r_in=14.0, w=7.5, trans=15.0, spacing_min=60.0, s_max=400.0, window=600.0, merge_gap=150.0, series_max=3, min_gain=15.0)
HP["La"] = np.pi * (HP["r_in"] + HP["w"] / 2) + 2 * HP["trans"]
def profile(Ly, xy, zs=None, step=30.0):
    if zs is None: zs = ndi.uniform_filter(Ly.raw.astype("float32"), size=5)
    xy = np.asarray(xy, float); seg = np.hypot(*np.diff(xy, axis=0).T); d = np.r_[0, np.cumsum(seg)]; n = max(int(d[-1] // step), 2); s = np.linspace(0, d[-1], n + 1)
    x = np.interp(s, d, xy[:, 0]); y = np.interp(s, d, xy[:, 1]); c = np.clip(((x - Ly.transform.c) / 30).astype(int), 0, zs.shape[1] - 1); r = np.clip(((Ly.transform.f - y) / 30).astype(int), 0, zs.shape[0] - 1)
    return s, ndi.uniform_filter1d(zs[r, c].astype(float), 3), np.c_[x, y]
def solve_stretch(gain, length, p=HP):
    """Smallest n >= 0 hairpins for a stretch of horizontal path length `length` that must gain `gain` m at gradient p['g']. Returns dict or None when no hairpin is needed."""
    L_req = gain / p["g"]
    if L_req <= length + 1e-9: return None
    for n in range(0, 40):
        legs = (gain - p["g_hp"] * p["La"] * n) / p["g"]
        if legs <= 0: break
        each = legs / (n + 1)
        if each <= p["s_max"] or n == 39:
            L = legs + n * p["La"]; ok_spacing = n == 0 or each >= p["spacing_min"]
            return dict(n=n, L=max(L, length), added=max(L, length) - length, leg_m=each, spacing_ok=bool(ok_spacing), series=bool(n > p["series_max"]), required_length=L_req)
    return dict(n=40, L=L_req, added=L_req - length, leg_m=0.0, spacing_ok=False, series=True, required_length=L_req)
def plan(Ly, xy, p=HP, zs=None, cost_per_km=None, rates=None):
    s, z, pts = profile(Ly, xy, zs); km = s[-1] / 1000; step = s[1] - s[0]; k = max(int(p["window"] // step), 2); flag = np.zeros(len(z), bool)
    for i in range(0, len(z) - k):
        if abs(z[i + k] - z[i]) / (s[i + k] - s[i]) > p["g"]: flag[i:i + k + 1] = True
    runs = []; i = 0
    while i < len(z):
        if flag[i]:
            j = i
            while j + 1 < len(z) and flag[j + 1]: j += 1
            if runs and s[i] - s[runs[-1][1]] < p["merge_gap"]: runs[-1][1] = j
            else: runs.append([i, j])
            i = j + 1
        else: i += 1
    R = dict(length_km=km, stretches=[], n_hairpins=0, added_km=0.0, n_series=0, n_spacing_fail=0)
    for a, b in runs:
        dz = np.diff(z[a:b + 1]); up, dn = float(dz[dz > 0].sum()), float(-dz[dz < 0].sum()); gain = max(up, dn); length = float(s[b] - s[a])
        if gain < p["min_gain"]: continue
        sol = solve_stretch(gain, length, p)
        if sol is None: continue
        sol.update(start_m=float(s[a]), end_m=float(s[b]), gain=gain, length=length)
        mid = [int(a + (b - a) * (q + 1) / (sol["n"] + 1)) for q in range(sol["n"])]; sol["hairpin_xy"] = [pts[m].tolist() for m in mid]; R["stretches"].append(sol)
        R["n_hairpins"] += sol["n"]; R["added_km"] += sol["added"] / 1000; R["n_series"] += int(sol["series"]); R["n_spacing_fail"] += int(not sol["spacing_ok"])
    r = {"rate_rm": 24883.0, "rate_cd": 1.509e6, "rate_km": 21.06e6, **(rates or {})}; ckm = (cost_per_km if cost_per_km is not None else r["rate_km"] / 1e6)   # Rs M per km
    R["hairpins_per_km"] = R["n_hairpins"] / max(km, 1e-9); R["new_length_km"] = km + R["added_km"]
    R["cost_added_length"] = R["added_km"] * ckm; R["cost_hairpins"] = R["n_hairpins"] * (2 * p["La"] * r["rate_rm"] + r["rate_cd"]) / 1e6; R["cost_total"] = R["cost_added_length"] + R["cost_hairpins"]
    need = float(np.clip(np.diff(z), 0, None).sum() + np.clip(-np.diff(z), 0, None).sum()) / p["g"] / 1000; R["required_km_total"] = need; R["feas_before"] = km / max(need, 1e-9); R["feas_after"] = R["new_length_km"] / max(need, 1e-9)
    return R
def test():
    class L_: pass
    Ly = L_(); import rasterio.transform as rt
    H = W = 400; zz = np.zeros((H, W), "float32")
    for c in range(W): zz[:, c] = 3.0 * c        # 10% ramp east: 3 m per 30 m cell
    Ly.raw = zz; Ly.transform = rt.Affine(30, 0, 0, 0, -30, 12000)
    xy = np.c_[np.linspace(300, 3300, 100), np.full(100, 6000.0)]   # 3 km, gain ~300 m (10%)
    pl = plan(Ly, xy, HP); st = pl["stretches"]; assert len(st) == 1, st
    g = st[0]["gain"]; Lreq = g / HP["g"]; assert abs(st[0]["required_length"] - Lreq) < 1e-6
    s_ = st[0]; assert s_["L"] >= Lreq - 1e-6 and s_["L"] <= Lreq + s_["n"] * HP["La"] + 1, (s_["L"], Lreq)
    assert s_["leg_m"] <= HP["s_max"] + 1e-6 and s_["spacing_ok"]
    flat = np.c_[np.linspace(300, 3300, 100), np.full(100, 6000.0)]; Ly.raw = np.zeros((H, W), "float32"); assert plan(Ly, flat, HP)["n_hairpins"] == 0
    return dict(gain_m=round(g, 1), n_hairpins=s_["n"], added_m=round(s_["added"], 1), leg_m=round(s_["leg_m"], 1), La_m=round(HP["La"], 1))
if __name__ == "__main__": print("hairpin test:", test())
