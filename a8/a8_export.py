"""A8 item 5: GIS export. Reads the 12-pair route set (routes.pkl) and a8/results/compare.csv; writes
  a8/results/export/routes.geojson  (EPSG:4326, one LineString per route with length, grade, hazard, structure-cost and hairpin attributes)
  a8/results/export/routes_utm43n.shp (+ zip)  (EPSG:32643, for QGIS)
  a8/results/export/route_summaries.pdf  (one page per pair: plan view on hillshade, long section with hairpin stretches, table)
Attributes carry the caveats: cost in Rs million is a reference-class screening figure (NH-510 Sikkim 2017 rates), NOT an HP PWD estimate; hairpins are a design-level count."""
import sys, os, pickle, json, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a8_hairpin as AH, a8_cost as AC
import geopandas as gpd
from shapely.geometry import LineString
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
os.makedirs("a8/results/export", exist_ok=True)
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); cmp_ = pd.read_csv("a8/results/compare.csv")
zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5); rows = []; geoms = []; extra = {}
for r in routes:
    T.p = T.Ly.lsm = folds[f"lsm_q{r['quad']}"].astype("float32"); s, z, pts = AH.profile(T.Ly, r["xy"], zs); g = np.abs(np.gradient(ndi_z := AC.ndi.uniform_filter1d(z, 3), s))
    rr = np.clip(((T.tf.f - pts[:, 1]) / 30).astype(int), 0, T.H - 1); cc = np.clip(((pts[:, 0] - T.tf.c) / 30).astype(int), 0, T.W - 1); hz = T.p[rr, cc]; hp = AH.plan(T.Ly, r["xy"], zs=zs)
    c = cmp_[(cmp_.quad == r["quad"]) & (cmp_.pair == r["pair"]) & (cmp_.name == r["name"])].iloc[0]
    rows.append(dict(quad=r["quad"], pair=r["pair"], route=r["name"], length_km=round(s[-1] / 1000, 3), ascent_m=round(float(np.clip(np.diff(z), 0, None).sum()), 1), descent_m=round(float(np.clip(-np.diff(z), 0, None).sum()), 1), max_grade_pct_90m=round(float(np.percentile(g, 98)) * 100, 1),
                     share_above_13pct=round(float((g > 0.13).mean()), 3), mean_landslide_p=round(float(hz.mean()), 3), p90_landslide_p=round(float(np.percentile(hz, 90)), 3), cut_m3_per_km=round(float(c.cut_m3_per_km)), wall_rm_per_km=round(float(c.wall_rm_per_km), 1), cross_drainage=int(c.n_cd),
                     cost_RsM_screening=round(float(c.cost_total), 1), cost_RsM_with_hairpins=round(float(c.cost_total_with_hp), 1), hairpins_6pct=int(hp["n_hairpins"]), hairpins_per_km=round(hp["hairpins_per_km"], 2), hairpin_added_km=round(hp["added_km"], 2), hairpin_series_flags=int(hp["n_series"]),
                     note="screening figures: reference-class rates (NH-510 Sikkim 2017), 30 m DSM; hairpins are a design-level count, not a layout"))
    ll = T.tr.transform(r["xy"][:, 0], r["xy"][:, 1]); geoms.append(LineString(np.c_[ll[0], ll[1]])); extra[(r["quad"], r["pair"], r["name"])] = (s, z, hp, hz)
df = pd.DataFrame(rows); gdf = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326"); gdf.to_file("a8/results/export/routes.geojson", driver="GeoJSON")
u = gdf.to_crs(32643); u.columns = [c[:10] if c != "geometry" else c for c in u.columns]; u.to_file("a8/results/export/routes_utm43n.shp")
import shutil; shutil.make_archive("a8/results/export/routes_utm43n", "zip", "a8/results/export", "routes_utm43n.shp") if False else None
for ext in ("shp", "shx", "dbf", "prj", "cpg"): pass
import zipfile
with zipfile.ZipFile("a8/results/export/routes_utm43n.zip", "w") as zf:
    for ext in ("shp", "shx", "dbf", "prj", "cpg"):
        f = f"a8/results/export/routes_utm43n.{ext}"
        if os.path.exists(f): zf.write(f, os.path.basename(f))
from matplotlib.colors import LightSource
ls = LightSource(315, 45); hs = ls.hillshade(T.Ly.raw.astype(float), vert_exag=2, dx=30, dy=30); COLS = dict(zip(["Real road", "Shortest", "Hand-set", "Learned (A1)", "Risk-averse", "Environment-first", "Access-first", "Flood-averse", "Bypass settlements"],
      ["#111111", "#8b95a1", "#d98f00", "#0b6aa8", "#c0392b", "#2e8b57", "#8e44ad", "#16a5a5", "#a0522d"]))
with PdfPages("a8/results/export/route_summaries.pdf") as pdf:
    for (q, p), g in df.groupby(["quad", "pair"]):
        fig = plt.figure(figsize=(11.7, 8.3)); fig.suptitle(f"Quadrant {q}, pair {p + 1}: eight router presets and the real road (screening results)", fontsize=12, fontweight="bold", x=0.02, ha="left")
        ax = fig.add_axes([0.04, 0.42, 0.40, 0.50]); allp = np.vstack([r["xy"] for r in routes if r["quad"] == q and r["pair"] == p]); pad = 1500
        x0, x1, y0, y1 = allp[:, 0].min() - pad, allp[:, 0].max() + pad, allp[:, 1].min() - pad, allp[:, 1].max() + pad; ext = [T.tf.c, T.tf.c + T.W * 30, T.tf.f - T.H * 30, T.tf.f]
        ax.imshow(hs, cmap="gray", extent=ext, vmin=0.2, vmax=1.0, origin="upper"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Plan view (hillshade, 30 m)", fontsize=9, loc="left")
        for r in routes:
            if r["quad"] == q and r["pair"] == p: ax.plot(r["xy"][:, 0], r["xy"][:, 1], color=COLS.get(r["name"], "k"), lw=2.4 if r["name"] in ("Real road", "Learned (A1)") else 1.2, label=r["name"])
        ax.legend(fontsize=6, loc="lower left", framealpha=0.85)
        ax2 = fig.add_axes([0.52, 0.47, 0.44, 0.40])
        for name in ("Real road", "Learned (A1)", "Shortest", "Risk-averse"):
            s, z, hp, hz = extra[(q, p, name)]; ax2.plot(s / 1000, z, color=COLS[name], lw=1.8, label=name)
            if name == "Learned (A1)":
                for st in hp["stretches"]: ax2.axvspan(st["start_m"] / 1000, st["end_m"] / 1000, color="#0b6aa8", alpha=0.12)
        ax2.set_xlabel("distance (km)", fontsize=8); ax2.set_ylabel("surface elevation (m)", fontsize=8); ax2.tick_params(labelsize=7); ax2.legend(fontsize=7); ax2.set_title("Long section (shaded: Learned route stretches steeper than 6%, where hairpins are planned)", fontsize=8, loc="left"); ax2.grid(alpha=.3)
        ax3 = fig.add_axes([0.04, 0.04, 0.92, 0.32]); ax3.axis("off"); cols = ["route", "length_km", "ascent_m", "max_grade_pct_90m", "share_above_13pct", "mean_landslide_p", "cut_m3_per_km", "cross_drainage", "cost_RsM_screening", "hairpins_6pct", "hairpins_per_km"]
        tb = ax3.table(cellText=g[cols].astype(str).values, colLabels=[c.replace("_", " ") for c in cols], loc="upper center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 1.35)
        fig.text(0.02, 0.012, "Screening figures only. Costs use reference-class rates (NHIDCL DPR NH-510 Sikkim 2017), not Himachal PWD rates. Elevations are a 30 m surface model (includes canopy). Hairpins are a design-level count (IRC:52-2019 cl. 6.10), not a layout.", fontsize=6.5, color="#555")
        pdf.savefig(fig); plt.close(fig)
print(len(gdf), "routes exported;", sorted(os.listdir("a8/results/export")))
