"""A7: bridge, tunnel and bypass assessment of one alignment (screening level, placeholder unit costs in the same relative units as A2).
 Bridges  every stream crossing (cell entering a stream cell). Span ~ SPAN_A x drainage_area_km2^SPAN_B metres (bankfull-width style scaling, a PLACEHOLDER relation), class: culvert < 6 m, bridge 6-30 m, major bridge > 30 m.
 Tunnels  candidate where the ground rises more than TUN_EXCESS m above the chord of the alignment 600 m before and after, for at least 200 m. Cost compares a tunnel (unit cost cTunnel per km) with leaving the climb at the surface
          (earthwork + grade excess, as A2 prices them). A candidate is a screening flag; it needs geology (GLiM is too coarse) and design.
 Gorges   candidate where the ground falls more than GORGE_DEPTH m below the chord 600 m before and after, for at least GORGE_MIN_M. Two options are priced: a bridge over the full span (CBR_BASE + CBR_PER_M x span + CBR_PER_MH x span x depth)
          or the surface option, descending and climbing out at the real-road 90th-percentile grade (extra length at the A2 per-km rate). The cheaper option is added to cost. The surface option overlaps with a7_geometry's development length, so the total is conservative (a PLACEHOLDER-rate screening).
 Bypass   every continuous stretch of 300 m or more through WorldCover built-up cells is a bypass candidate; reported as km through settlement."""
import numpy as np
import a7_hydro as HY
SPAN_A, SPAN_B = 4.0, 0.45; TUN_EXCESS, TUN_MIN_M = 40.0, 200.0; CBR_BASE, CBR_PER_M, CTUNNEL_KM = 5.0, 0.08, 400.0; BYPASS_MIN_M = 300.0; GORGE_DEPTH, GORGE_MIN_M, CBR_PER_MH, G_REF = 30.0, 150.0, 0.004, 0.13
def _rc(Ly, pts):
    c = np.clip(((pts[:, 0] - Ly.transform.c) / 30).astype(int), 0, Ly.raw.shape[1] - 1); r = np.clip(((Ly.transform.f - pts[:, 1]) / 30).astype(int), 0, Ly.raw.shape[0] - 1); return r, c
def runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None: start = i
        if not v and start is not None: out.append((start, i)); start = None
    if start is not None: out.append((start, len(mask)))
    return out
def assess(Ly, acc, pts, R=None):
    """pts: path resampled to 30 m (UTM xy). R: A2 rates dict (cEarth, cGrade). Returns counts, costs and flags."""
    R = R or {}; r, c = _rc(Ly, pts); z = Ly.raw[r, c].astype(float); step = np.maximum(np.hypot(*np.diff(pts, axis=0).T), 1e-6); s = np.r_[0, np.cumsum(step)]
    st = Ly.stream[r, c]; cross = np.flatnonzero(st[1:] & ~st[:-1]) + 1; spans = []
    for k in cross:
        a_km2 = float(acc[r[k], c[k]]) * 0.0009; spans.append(SPAN_A * max(a_km2, 0.001) ** SPAN_B)
    spans = np.array(spans) if spans else np.zeros(0); Q = np.zeros(0); pipes = np.zeros(0, int)
    if len(cross):
        Q = HY.design_flow([float(acc[r[k], c[k]]) * 0.0009 for k in cross], Ly.slope[r[cross], c[cross]], R.get("stage", 1.0)); kind, pipes, hspan = HY.size(Q)
        spans = np.where(kind == "culvert", np.minimum(spans, 5.9), np.maximum(spans, hspan))        # a culvert keeps a span below 6 m; a bridge takes the larger of the bankfull and hydraulic span
    cls = dict(culvert=int((spans < 6).sum()), bridge=int(((spans >= 6) & (spans <= 30)).sum()), major_bridge=int((spans > 30).sum()))
    bridge_cost = float((CBR_BASE + CBR_PER_M * spans).sum())
    win = int(600 / 30); tun = []; excess = np.zeros(len(z))
    for i in range(len(z)):
        a, b = max(i - win, 0), min(i + win, len(z) - 1)
        if b > a: excess[i] = z[i] - (z[a] + (z[b] - z[a]) * (s[i] - s[a]) / max(s[b] - s[a], 1e-6))
    for a, b in runs(excess > TUN_EXCESS):
        L = s[b - 1] - s[a] + 30
        if L >= TUN_MIN_M:
            seg_excess = float(excess[a:b].max()); surf = R.get("cEarth", 40.0) * (L / 1000) * np.tan(np.radians(35)) * seg_excess / 100 + R.get("cGrade", 150.0) * 0.1 * (L / 1000); tun.append(dict(km=L / 1000, max_cut_m=seg_excess, tunnel_cost=CTUNNEL_KM * L / 1000, surface_cost=float(surf)))
    gor = []; deficit = -excess
    for a, b in runs(deficit > GORGE_DEPTH):
        L = s[b - 1] - s[a] + 30; depth = float(deficit[a:b].max())
        if L >= GORGE_MIN_M:
            bridge = CBR_BASE + CBR_PER_M * L + CBR_PER_MH * L * depth; per_km = R.get("cBase", 10.0) + R.get("mAnn", 0.2) * R.get("pv", 11.3); surface = per_km * (2 * depth / G_REF) / 1000
            gor.append(dict(km=L / 1000, depth_m=depth, bridge_cost=float(bridge), surface_cost=float(surface), cheaper="bridge" if bridge < surface else "surface"))
    gorge_cost = float(sum(min(g["bridge_cost"], g["surface_cost"]) for g in gor))
    built = (Ly.lc[r, c] == 50); byp = [(a, b) for a, b in runs(built) if s[b - 1] - s[a] + 30 >= BYPASS_MIN_M]
    return dict(n_stream_crossings=int(len(cross)), **{"n_" + k: v for k, v in cls.items()}, bridge_cost=bridge_cost, mean_span_m=float(spans.mean()) if len(spans) else 0.0, n_tunnel_candidates=len(tun), tunnel_km=float(sum(t["km"] for t in tun)),
                tunnel_candidates=tun, design_flow_max_m3s=float(Q.max()) if len(Q) else 0.0, culvert_pipes=int(pipes[spans < 6].sum()) if len(Q) else 0, n_gorge_crossings=len(gor), gorge_cost=gorge_cost, gorge_options=gor, n_bypass_candidates=len(byp), km_through_settlement=float(step[built[1:]].sum() / 1000))
