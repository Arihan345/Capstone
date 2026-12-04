"""A7: design flow and waterway sizing at each stream crossing (screening level, placeholder inputs).
Rational method  Q = 0.278 C i A  (m3/s; i in mm/h, A in km2)
  A   contributing area from the D8 flow accumulation (cells x 0.0009 km2)
  tc  Kirpich: tc[min] = 0.0195 L^0.77 S^-0.385, L flow length in m (Hack: L_km = 1.4 A^0.6), S channel slope taken from the local DEM slope, clipped to 2..25 percent
  i   IMD/IRC form  i = (P24 / 24) x (24 / tc_h)^(2/3), with P24 the design daily rainfall
  P24 = ERA5 p99 monsoon day (73.4 mm) x flood-stage scale of the rainfall scenario (1.0 baseline ... 2.0 for p99). ERA5 is a 25 km product and underestimates point extremes in the Dhauladhar, so this is a PLACEHOLDER;
       replace it with the IMD / IRC:SP:13 value for the return period of the structure (25 years for culverts, 50 for small bridges) before quoting any waterway size.
  C   0.5 everywhere (placeholder; a land-cover based value needs the catchment polygon).
Sizing: culvert pipes of 1.2 m diameter carry 2.5 m3/s each (full-flow at 3 m/s, derated); more than 4 pipes means a bridge. Bridge clear span = Q / (depth 2.5 m x velocity 4 m/s) x 1.3 for freeboard and abutments, at least 6 m."""
import numpy as np
P24_BASE, C_RUN, Q_PIPE, MAX_PIPES, V_B, D_B = 73.4, 0.5, 2.5, 4, 4.0, 2.5
def design_flow(a_km2, slope_deg, stage=1.0, p24=None):
    a = np.maximum(np.asarray(a_km2, float), 1e-4); L = 1.4 * a ** 0.6 * 1000; S = np.clip(np.tan(np.radians(slope_deg)), 0.02, 0.25)
    tc_h = np.maximum(0.0195 * L ** 0.77 * S ** -0.385 / 60.0, 0.1); P = (P24_BASE if p24 is None else p24) * stage
    i = P / 24.0 * (24.0 / tc_h) ** (2.0 / 3.0); return 0.278 * C_RUN * i * a
def size(Q):
    """Returns (kind, pipes, span_m) for design flows Q (array)."""
    Q = np.asarray(Q, float); pipes = np.ceil(Q / Q_PIPE).astype(int); span = np.maximum(Q / (D_B * V_B) * 1.3, 6.0)
    kind = np.where(pipes <= MAX_PIPES, "culvert", np.where(span <= 30, "bridge", "major_bridge")); return kind, pipes, span
