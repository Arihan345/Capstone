"""Per-alignment engineering and risk metrics (inputs to the MCDA ranking)."""
import numpy as np

def metrics(path, dem, slope, lsm, res=30.0, stream=None):
    rc = np.array(path)
    z = dem[rc[:, 0], rc[:, 1]]
    step = np.hypot(np.diff(rc[:, 0]), np.diff(rc[:, 1])) * res
    grade = np.abs(np.diff(z)) / step
    # Single-cell grades are noisy at 30 m; judge road gradient over ~150 m (5-cell) windows.
    k = 5
    wz = np.convolve(z, np.ones(k) / k, mode="valid") if len(z) > k else z
    wd = np.convolve(np.r_[0, np.cumsum(step)], np.ones(k) / k, mode="valid") if len(z) > k else np.r_[0, np.cumsum(step)]
    win_grade = np.abs(np.diff(wz)) / np.maximum(np.diff(wd), 1e-6)
    geo = _geometry(rc, z, step, res, slope, grade, stream)
    return {
        **geo,
        "length_km": step.sum() / 1000,
        "mean_grade_%": 100 * grade.mean(),
        "max_grade_150m_%": 100 * win_grade.max(),
        "km_over_8%_grade": float(step[: len(win_grade)][win_grade > 0.08].sum() / 1000),
        "rise_m": float(np.clip(np.diff(z), 0, None).sum()),   # cumulative climb
        "mean_susceptibility": float(lsm[rc[:, 0], rc[:, 1]].mean()),
        "km_high_risk": float(step[(lsm[rc[1:, 0], rc[1:, 1]] > 0.5)].sum() / 1000),
        "mean_terrain_slope_deg": float(slope[rc[:, 0], rc[:, 1]].mean()),
    }


def exposure(path, transform, slide_xy, radius_m=150.0):
    """Number of recorded landslides (projected x,y array) within radius_m of the alignment.
    Reported separately from the AHP criteria: the susceptibility model was trained on these
    points, so this is an in-sample check, not independent validation."""
    from scipy.spatial import cKDTree
    xy = np.array([transform * (c + .5, r + .5) for r, c in path])
    d, _ = cKDTree(xy).query(np.asarray(slide_xy))
    return int((d <= radius_m).sum())


def _geometry(rc, z, step, res, slope, grade, stream):
    """Plan-view and earthwork indicators. Thresholds are this project's choices, not IRC values."""
    k = 5
    xy = rc[:, ::-1].astype(float) * res               # (x=col, y=row) in metres
    if len(xy) > k + 6:
        ker = np.ones(k) / k
        xy = np.c_[np.convolve(xy[:, 0], ker, "valid"), np.convolve(xy[:, 1], ker, "valid")]
    d = np.diff(xy, axis=0)
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs(np.diff(ang))                        # radians per step
    km = max(step.sum() / 1000, 1e-6)
    # sharp bend = run where heading changes > 60 deg within ~5 steps (~150 m)
    win = np.abs(ang[5:] - ang[:-5]) if len(ang) > 5 else np.array([0.0])
    hot = win > np.radians(60)
    bends = int(np.sum(hot[1:] & ~hot[:-1]) + (1 if hot[0] else 0))
    # rise-and-fall reversals: direction changes after >= 10 m of elevation change
    zs = np.convolve(z, np.ones(k) / k, "valid") if len(z) > k else z
    rev, last, ext = 0, 0, zs[0]
    for v in zs[1:]:
        if last >= 0 and v < ext - 10: rev += last > 0; last = -1; ext = v
        elif last <= 0 and v > ext + 10: rev += last < 0; last = 1; ext = v
        else: ext = max(ext, v) if last >= 0 else min(ext, v)
    straight = np.hypot(*(rc[-1] - rc[0])) * res / 1000
    tan_s = np.tan(np.radians(slope[rc[1:, 0], rc[1:, 1]]))
    cross = np.sqrt(np.clip(tan_s ** 2 - grade ** 2, 0, None))
    out = {
        "turning_deg_per_km": float(np.degrees(turn.sum()) / km),
        "sharp_bends": bends,
        "directness": float(km / max(straight, 1e-6)),
        "grade_reversals": int(rev),
        "earthwork_index": float((cross * step).sum() / 1000),   # sum of cross-slope x length: relative, not m3
    }
    if stream is not None:
        on = stream[rc[:, 0], rc[:, 1]]
        out["stream_crossings"] = int(np.sum(on[1:] & ~on[:-1]))
    return out
