"""End-to-end run. Needs in data/raw: Copernicus DEM tile, hp_landslides.csv (GSI inventory, lat/lon).
Optional: rivers.shp. Usage: python run_pipeline.py
Edit START/GOAL (lon, lat) below."""
import numpy as np, geopandas as gpd, rasterio
from pathlib import Path
from rasterio.transform import rowcol
from pyproj import Transformer
from src import mcda, roads
from src import config as C, grid, features, inventory, model, cost, pathfind, viz, alignments

START = (76.2619, 32.0998)   # Kangra town (elev ~636 m)
GOAL  = (76.3213, 32.2426)   # McLeod Ganj (elev ~1690 m)

dem, transform = grid.onto_grid(C.RAW / "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif")
rivers = gpd.read_file(C.RAW / "rivers.shp") if (C.RAW / "rivers.shp").exists() else None
if rivers is not None:
    rivers = rivers.to_crs(C.CRS)
stack, names = features.build_stack(dem, transform, rivers=rivers)

pos = inventory.from_csv(C.RAW / "hp_landslides.csv", lon="lon", lat="lat")
pos = pos.drop_duplicates("geometry")
pos = pos.cx[transform.c : transform.c + transform.a * dem.shape[1], transform.f + transform.e * dem.shape[0] : transform.f].reset_index(drop=True)
print("training positives inside study area:", len(pos))
neg = inventory.sample_negatives(pos, dem.shape, transform, n=len(pos))
Xp = inventory.sample_stack(stack, transform, pos)
Xn = inventory.sample_stack(stack, transform, neg)
X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
xy = np.array([[p.x, p.y] for p in list(pos.geometry) + list(neg.geometry)])
ok = np.isfinite(X).all(1); X, y, xy = X[ok], y[ok], xy[ok]
print("features:", names)
print("random CV AUC :", model.evaluate(X, y))
print("spatial CV AUC:", model.spatial_cv(X, y, xy), "(honest number - report this one)")

# Robustness: is the AUC gain from the new features larger than negative-sampling noise?
_old = {"elevation", "slope", "curvature", "tri", "aspect_sin", "aspect_cos", "flow_acc_log", "twi", "dist_stream"}
_res = {"9 original": [], "14 with new": []}
for _sd in range(5):
    _neg = inventory.sample_negatives(pos, dem.shape, transform, n=len(pos), seed=_sd)
    _X = np.vstack([Xp, inventory.sample_stack(stack, transform, _neg)]); _y = np.r_[np.ones(len(Xp)), np.zeros(len(_neg))]
    _xy = np.array([[q.x, q.y] for q in list(pos.geometry) + list(_neg.geometry)])
    _ok = np.isfinite(_X).all(1)
    _cols = [i for i, n_ in enumerate(names) if n_ in _old]
    _res["9 original"].append(model.spatial_cv(_X[_ok][:, _cols], _y[_ok], _xy[_ok], seed=_sd)["rf"])
    _res["14 with new"].append(model.spatial_cv(_X[_ok], _y[_ok], _xy[_ok], seed=_sd)["rf"])
print("\nRobustness, spatial-CV RF AUC over 5 negative-sampling seeds:")
for _k, _v in _res.items(): print(f"  {_k}: mean {np.mean(_v):.3f}, sd {np.std(_v):.3f}, runs {np.round(_v, 3).tolist()}")

m = model.fit(X, y, kind="rf")
imp = sorted(zip(names, m.feature_importances_), key=lambda t: -t[1])
print("importance:", ", ".join(f"{n}={v:.2f}" for n, v in imp))
lsm = model.predict_raster(m, stack)
slope = stack[names.index("slope")]
Path("models").mkdir(exist_ok=True); Path("output").mkdir(exist_ok=True)
tf = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
rc = lambda p: rowcol(transform, *tf.transform(*p))
dem_f = np.nan_to_num(dem, nan=float(np.nanmedian(dem)))
from scipy import ndimage as ndi
dem_m = ndi.uniform_filter(dem_f, size=3)   # 90 m smoothing: same ruler for grade/rise of every alignment (the DSM is noisy at 30 m)

# ---- Existing road (data/raw/existing_road.geojson): loaded first so a road-reuse scenario can use it ----
def _is_json(p):   # skip missing files and failed Overpass downloads (those are HTML error pages)
    return p.exists() and p.read_text(errors="ignore").lstrip().startswith("{")
road_json = next((p for p in (C.RAW / "existing_road.geojson", C.RAW / "osm_roads.json") if _is_json(p)), C.RAW / "none")
existing = None; existing_cells = None; reuse = None
if road_json.exists():
    g = roads.load_graph(road_json)
    s_xy, g_xy = tf.transform(*START), tf.transform(*GOAL)
    xy_path, snaps = roads.road_path(g, s_xy, g_xy)
    cells = [c for c in roads.to_cells(xy_path, transform) if 0 <= c[0] < dem_f.shape[0] and 0 <= c[1] < dem_f.shape[1]]
    existing_cells = cells
    reuse = np.zeros(dem_f.shape, bool)
    for r_, c_ in cells: reuse[max(r_-1,0):r_+2, max(c_-1,0):c_+2] = True

# Terms for the new cost components
stream = stack[names.index('flow_acc_log')] > np.log1p(500)
tan_slope = np.tan(np.radians(ndi.uniform_filter(slope, size=3)))

# Alignments from weightings of (construction effort, landslide risk). Same grade rules for all.
# (construction, landslide, env, colour, earthwork weight, reuse-existing-road factor)
SCENARIOS = {"Cheapest":  (0.90, 0.10, 0.0, "red",   1.0, 1.0),
             "Balanced":  (0.50, 0.50, 0.0, "blue",  0.5, 1.0),
             "Safest":    (0.05, 0.95, 0.0, "green", 0.2, 1.0)}
if reuse is not None:
    SCENARIOS["Road-reuse"] = (0.50, 0.50, 0.0, "purple", 0.5, 0.3)
routes, rows = {}, {}
for name, (wc, wl, we, color, ew, rf) in SCENARIOS.items():
    c = cost.build(slope, lsm, landuse_cost=np.zeros_like(slope), w=(wc, wl, we))
    path, total = pathfind.dijkstra(c, rc(START), rc(GOAL), dem=dem_f, tan_slope=tan_slope, earth_weight=ew,
                                    stream=stream, crossing_penalty=3.0, reuse=reuse, reuse_factor=rf)
    if path is None:
        print(f"[{name}] no feasible path under grade limit"); continue
    routes[name] = (path, color); rows[name] = alignments.metrics(path, dem_m, slope, lsm, stream=stream)
    rows[name]["recorded_slides_within_150m"] = alignments.exposure(path, transform, [[p.x, p.y] for p in pos.geometry])
if not routes:
    raise SystemExit("No feasible path for any scenario: move START/GOAL or relax max_grade in pathfind.dijkstra.")
import pandas as pd
table = pd.DataFrame(rows).T.round(2)
print(table.to_string()); table.to_csv("output/alignments.csv")

# How different are our own routes from each other? (share of A's length within 150 m of B)
from scipy.spatial import cKDTree
_xy = {n: np.array([transform * (c + .5, r + .5) for r, c in routes[n][0]]) for n in routes}
pair = pd.DataFrame({b: {a: round(100 * float((cKDTree(_xy[b]).query(_xy[a])[0] <= 150).mean()), 1) for a in routes} for b in routes})
print("\nShare of row-route within 150 m of column-route (%):"); print(pair.to_string()); pair.to_csv("output/route_overlap.csv")
keep = []
for n in routes:
    if all(min(pair.loc[n, k], pair.loc[k, n]) < 95 for k in keep): keep.append(n)
    else: print(f"[{n}] is >=95% covered by an already-kept route: treated as a duplicate and excluded from ranking")
routes = {k: routes[k] for k in keep}; rows = {k: rows[k] for k in keep}; table = table.loc[keep]

w, cr, scores = mcda.rank_alternatives(table)
print("\nAHP weights:", dict(zip(mcda.CRITERIA, w.round(3))))
print(f"Consistency ratio: {cr:.3f} ({'OK' if cr < 0.10 else 'REVISE JUDGMENTS'}; threshold 0.10)")
print("Ranking (higher = better):"); print(scores.round(3).to_string())
# ---- Comparison with the existing road (path loaded earlier, above) ----
if existing_cells is not None:
    cells = existing_cells
    _r = np.array(cells); _st = np.maximum(np.hypot(*np.diff(_r, axis=0).T), 1)
    _g = np.abs(np.diff(dem_f[_r[:, 0], _r[:, 1]])) / (_st * 30)
    print(f"\nExisting road under the router's rules: {100*(slope[_r[:,0],_r[:,1]]>30).mean():.0f}% of its cells are steeper than 30 deg (blocked), {100*(_g>0.25).mean():.0f}% of its steps exceed 25% grade (blocked)")
    existing = alignments.metrics(cells, dem_m, slope, lsm, stream=stream)
    existing["length_km"] = float(np.hypot(*np.diff(np.array(xy_path), axis=0).T).sum() / 1000)   # true polyline length, not cell staircase
    existing["recorded_slides_within_150m"] = alignments.exposure(cells, transform, [[p.x, p.y] for p in pos.geometry])
    cmp = pd.DataFrame({**rows, "Existing road": existing}).T.round(2)
    cmp["overlap_with_existing_%"] = [round(100 * roads.overlap_share([transform * (c + .5, r + .5) for r, c in routes[n][0]], g), 1) if n in routes else 100.0 for n in cmp.index]
    print(f"\nExisting road (snapped {snaps[0]:.0f} m / {snaps[1]:.0f} m from start/goal):")
    print(cmp.to_string()); cmp.to_csv("output/road_comparison.csv")
else:
    print("\n(no data/raw/osm_roads.json - skipping existing-road comparison)")

sens = mcda.sensitivity(table, w)
print("Share of 2000 perturbed weight sets where each route ranks first:", {k: f"{v:.0%}" for k, v in sens.items()})
rk = scores.rename("score").to_frame()
rk["rank"] = range(1, len(rk) + 1); rk["first_share"] = pd.Series(sens)
rk.to_csv("output/ranking.csv")


import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 4, figsize=(16, 11))
for a, n, lyr in zip(ax.ravel(), names + ["susceptibility"], list(stack) + [lsm]):
    a.imshow(lyr, cmap="viridis"); a.set_title(n); a.axis("off")
for a in ax.ravel()[len(names) + 1:]: a.axis("off")
plt.tight_layout(); plt.savefig("output/feature_qa.png", dpi=90); print("saved output/feature_qa.png")
mp = viz.base_map(); viz.lsm_overlay(mp, lsm, transform)
for name, (path, color) in routes.items():
    viz.add_alignment(mp, pathfind.path_to_xy(path, transform), f"{name} (rank {list(scores.index).index(name) + 1}, score {scores[name]:.2f})", color, popup=table.loc[name].to_frame().to_html())
if existing is not None:
    viz.add_alignment(mp, xy_path, "Existing road (OSM)", "black")
mp.save("output/map.html"); print("saved output/map.html")
