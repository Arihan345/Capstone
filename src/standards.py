"""Indian hill-road geometric standards used by the twin, with their sources and verification status.
Verified on 28 Nov 2026 against published tables (IRC SP 48-1998 Table 3.11 and SP 20 Tables 2.15 and 2.19 as reproduced in public IRC summaries; IRC SP 84 and IRC 52 for hairpins).
STILL TO CHECK by a person against the paper/IRC-licensed copy before any design use: the exact clause numbers, and the current 2019 revisions (IRC 52-2019, SP 73-2019, SP 84-2019), which may differ.
Terrain class is set by cross slope: plain 0-10, rolling 10-25, mountainous 25-60, steep >60 percent."""
GRADIENT = {  # percent: (ruling, limiting, exceptional)
    "mountainous":            (5.0, 6.0, 7.0),    # mountainous terrain, and steep terrain above 3000 m
    "steep_below_3000m":      (6.0, 7.0, 8.0)}
EXCEPTIONAL_MAX_LENGTH_M = 100.0                  # exceptional gradient only for short stretches, separated by gentler grade
MIN_GRADIENT_PCT = 0.5                            # drainage
CURVE_RADIUS_M = {  # (ruling minimum, absolute minimum), not snowbound / snowbound
    "mountainous": {"not_snowbound": (20.0, 14.0), "snowbound": (23.0, 15.0)},
    "steep":       {"not_snowbound": (20.0, 14.0), "snowbound": (23.0, 15.0)}}
HAIRPIN = dict(min_inner_radius_m=14.0, min_transition_m=15.0, max_gradient_pct=2.5, min_gradient_pct=0.5, spacing_m=60.0, superelevation_pct=10.0, min_carriageway_two_lane_m=11.5)
GRADE_COMPENSATION_K = 75.0                       # effective grade on a curve = grade - 75/R (percent, R in metres), not below 4 percent
def gradient_class(terrain, elevation_m):
    """Which gradient row applies: mountainous terrain uses the first row at any elevation; steep terrain uses row two below 3000 m and row one above."""
    return GRADIENT["mountainous"] if terrain == "mountainous" or elevation_m > 3000 else GRADIENT["steep_below_3000m"]
def terrain_class(cross_slope_pct):
    return "plain" if cross_slope_pct < 10 else "rolling" if cross_slope_pct < 25 else "mountainous" if cross_slope_pct < 60 else "steep"
def effective_grade(grade_pct, radius_m):
    return max(grade_pct - GRADE_COMPENSATION_K / max(radius_m, 1e-6), 4.0) if grade_pct > 4.0 else grade_pct
