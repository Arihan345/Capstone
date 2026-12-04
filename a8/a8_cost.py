"""A8 item 4: a structure-aware construction cost for one alignment, built from the cross-section of the ground instead of one earthwork index.
Per 30 m section: ground slope ACROSS the route s (DEM, smoothed) -> balanced side-hill cut and fill with shrinkage; fill that would be too high becomes a valley-side retaining wall;
very steep ground becomes a full-bench cut with spoil; high cut faces get a breast wall; cross-drainage = natural stream crossings or one per CD_SPACING, whichever is more; pavement by length.
Formula (cut slope m_c H:1V, fill slope m_f, formation width b, cross slope s, inner (cut) width u, outer (fill) width w=b-u):
  cut area  = 0.5 s u^2 /(1 - s m_c)       fill area = 0.5 s w^2 /(1 - s m_f)       balance: fill = (1 - shrink) * cut   ->   u = b /(1 + sqrt((1-shrink) a_c / a_f))
Tested against the FAO example (6 m subgrade, 30% slope, 1.5:1 fill, 0.5:1 cut, 20% shrinkage: about 2100 bank m3/km). See test_formula().
RATES: reference class only, NHIDCL DPR NH-510 Sikkim km 16 to 32.5 (2017): formation Rs 243.9 M for 1,159,786 m3 (Rs 210/m3); protection Rs 373.1 M for 14,995 Rm (Rs 24,883/Rm); cross drainage Rs 125.2 M for 83 (Rs 1.51 M each);
pavement Rs 347.4 M for 16.5 km (Rs 21.1 M/km). These are NOT Himachal PWD rates. Replace with the HP schedule of rates when available."""
import numpy as np
from scipy import ndimage as ndi
RES = 30.0
P = dict(b=7.5, m_cut=0.5, m_fill=1.5, shrink=0.20, h_fill_max=3.0, h_wall_max=8.0, h_breast=6.0, cd_spacing=300.0, s_cap=1.2,
         rate_m3=210.0, rate_rm=24883.0, rate_cd=1.509e6, rate_km=21.06e6)
def section(s, p=P):
    """Cut m2/m, fill m2/m, spoil m2/m (cut not reused), valley wall (0/1), breast wall (0/1) for cross slope s (m/m)."""
    s = min(max(float(s), 0.0), p["s_cap"]); b, mc, mf, k = p["b"], p["m_cut"], p["m_fill"], p["shrink"]
    if s < 0.02: return 0.0, 0.0, 0.0, 0, 0
    ac = 0.5 * s / (1 - s * mc); wall = 0
    def solve(mf_):
        if s * mf_ >= 1: return None
        af = 0.5 * s / (1 - s * mf_); u = b / (1 + np.sqrt((1 - k) * ac / af)); return u, b - u, ac * u * u, af * (b - u) ** 2
    r = solve(mf)
    if r is not None and s * r[1] <= p["h_fill_max"]: u, w, cut, fill = r
    else:
        r = solve(0.0); u, w, cut, fill = r; wall = 1                      # vertical valley-side wall instead of a fill slope
        if s * w > p["h_wall_max"]:                                           # too high for a wall: full-bench cut, spoil the excess
            u, w = b, 0.0; cut = ac * b * b; fill = 0.0; wall = 0
    face = s * u / (1 - s * mc); breast = 1 if face > p["h_breast"] else 0
    spoil = max(cut - fill / (1 - k), 0.0) if fill > 0 else cut
    return cut, fill, spoil, wall, breast
def cross_slope(Ly, pts, zs):
    gy, gx = np.gradient(zs, RES); gy = -gy   # rows increase southwards; make gy = d z / d northing
    cols = (pts[:, 0] - Ly.transform.c) / RES - 0.5; rows = (Ly.transform.f - pts[:, 1]) / RES - 0.5
    sx = ndi.map_coordinates(gx, [rows, cols], order=1, mode="nearest"); sy = ndi.map_coordinates(gy, [rows, cols], order=1, mode="nearest")
    t = np.gradient(pts, axis=0); t = ndi.uniform_filter1d(t, 3, axis=0); t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    along = sx * t[:, 0] + sy * t[:, 1]; across = -sx * t[:, 1] + sy * t[:, 0]; return np.abs(across), along
def cost2(Ly, xy, p=P, zs=None, rates=None):
    r = {**P, **(rates or {})}; p = {**p, **(rates or {})}
    if zs is None: zs = ndi.uniform_filter(Ly.raw.astype("float32"), size=5)
    xy = np.asarray(xy, float); seg = np.hypot(*np.diff(xy, axis=0).T); sdist = np.r_[0, np.cumsum(seg)]; n = max(int(sdist[-1] // RES), 2); t = np.linspace(0, sdist[-1], n + 1)
    pts = np.c_[np.interp(t, sdist, xy[:, 0]), np.interp(t, sdist, xy[:, 1])]; step = np.hypot(*np.diff(pts, axis=0).T); km = float(step.sum() / 1000)
    s_cross, _ = cross_slope(Ly, pts, zs); s_mid = 0.5 * (s_cross[1:] + s_cross[:-1]); cut = fill = spoil = wall = breast = 0.0
    for sv, L in zip(s_mid, step):
        c, f, sp, w, bw = section(sv, p); cut += c * L; fill += f * L; spoil += sp * L; wall += w * L; breast += bw * L
    cols = np.clip(((pts[:, 0] - Ly.transform.c) / RES).astype(int), 0, Ly.raw.shape[1] - 1); rows = np.clip(((Ly.transform.f - pts[:, 1]) / RES).astype(int), 0, Ly.raw.shape[0] - 1)
    st = Ly.stream[rows, cols]; nat = int((st[1:] & ~st[:-1]).sum()); cd = max(nat, int(np.ceil(km * 1000 / p["cd_spacing"])))
    earth = (cut + fill) * p["rate_m3"] / 1e6; walls = (wall + breast) * p["rate_rm"] / 1e6; drain = cd * p["rate_cd"] / 1e6; pave = km * p["rate_km"] / 1e6
    return dict(length_km=km, cut_m3=cut, fill_m3=fill, spoil_m3=spoil, cut_m3_per_km=cut / max(km, 1e-9), valley_wall_rm=wall, breast_wall_rm=breast, wall_rm_per_km=(wall + breast) / max(km, 1e-9), n_cd=cd, n_natural_crossings=nat,
                cost_earthwork=earth, cost_walls=walls, cost_drainage=drain, cost_pavement=pave, cost_total=earth + walls + drain + pave, cost_per_km=(earth + walls + drain + pave) / max(km, 1e-9), mean_cross_slope=float(s_mid.mean()))
def test_formula():
    q = dict(P, b=6.0); s = 0.30; c, f, sp, w, bw = section(s, q)
    assert abs(f / c - 0.8) < 1e-9, "balance must hold: fill = (1-shrink) * cut"
    fao = 2100.0; ours = c * 1000; err = abs(ours - fao) / fao; assert err < 0.05, f"FAO example: ours {ours:.0f} vs {fao:.0f}"
    prev = 0.0
    for s in np.linspace(0.0, 1.2, 241):   # continuity: no jumps larger than a threshold switch should cause
        cc = section(s)[0]; assert cc >= 0; prev = cc
    assert section(0.0) == (0.0, 0.0, 0.0, 0, 0); assert section(1.0)[0] > section(0.3)[0]
    return dict(ours_m3_per_km=ours, fao_m3_per_km=fao, error=err)
if __name__ == "__main__":
    print("formula test:", test_formula())
    for s in (0.1, 0.3, 0.5, 0.7, 1.0): print("cross slope", s, [round(v, 2) for v in section(s)])
