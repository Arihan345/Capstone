"""A10: landslide-scar mapping from Sentinel-2 L2A (pre- and post-monsoon pair) and an independent check of the hazard model on the new scars.
Per pair (year): 20 m grid; NDVI, NBR, bare-soil index; scar candidate = vegetated before (NDVI > 0.40), bare and bright after (NDVI < 0.22, red > 0.10), NDVI drop > 0.30, bare-soil index up, valid in both scenes
(scene classification: vegetation or bare soil only, so cloud, shadow, snow and water are excluded), connected patch of at least 6 pixels (0.24 ha). Then on the 30 m project grid: scar fraction >= 0.3, slope >= 15 degrees,
elevation < 2800 m, not cropland, built-up, water or wetland (WorldCover), which removes harvest and snow changes.
Check: AUC of the held-out hazard map (per-quadrant fold, as in A1) for scar cells against slope-matched control cells in the same box; share of scar cells within 300 m of the historical inventory.
Usage: PYTHONPATH=. python a10/a10_scars.py <folder with s2_<year>_pre/post files> <year>   -> a10/results/scars_<year>.{npz,json}"""
import sys, os, json, numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "a1")
import a1_rsf as S
FOL = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/dev--Capstone/data/sentinel"
KEYS = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("2024_pre", "2024_post"); YEAR = f"{KEYS[0]}__{KEYS[1]}"   # scene keys like 2024_pre (before) and 2025_pre (after); same-season pairs avoid leaf-fall changes

def load(tag, band, shape=None):
    with rasterio.open(f"{FOL}/s2_{KEYS[tag]}_{band}.tif") as s:
        if shape is None or s.shape == shape: return s.read(1).astype("float32"), s.transform, s.crs, s.shape
        return s.read(1, out_shape=shape, resampling=Resampling.average).astype("float32"), s.transform, s.crs, s.shape
def refl(a): return np.clip(a / 10000.0, 0, 1.5)         # Earth Search COGs here already have the 1000 offset removed (red median DN 791)
_, T20, CRS, SH = load(0, "swir16")
B = {}
for tag in (0, 1):
    scl = rasterio.open(f"{FOL}/s2_{KEYS[tag]}_scl.tif").read(1)
    bands = {b: refl(load(tag, b, SH)[0]) for b in ("blue", "red", "nir", "swir16", "swir22")}
    ndvi = (bands["nir"] - bands["red"]) / (bands["nir"] + bands["red"] + 1e-6); nbr = (bands["nir"] - bands["swir22"]) / (bands["nir"] + bands["swir22"] + 1e-6)
    bsi = ((bands["swir16"] + bands["red"]) - (bands["nir"] + bands["blue"])) / ((bands["swir16"] + bands["red"]) + (bands["nir"] + bands["blue"]) + 1e-6)
    B[tag] = dict(ndvi=ndvi, nbr=nbr, bsi=bsi, red=bands["red"], valid=np.isin(scl, (4, 5)))
    print(tag, "valid share", round(float(B[tag]["valid"].mean()), 3), "NDVI p5/p50/p95", np.percentile(ndvi[B[tag]["valid"]], [5, 50, 95]).round(2), flush=True)
a, b = B[0], B[1]
cand = a["valid"] & b["valid"] & (a["ndvi"] > 0.40) & (b["ndvi"] < 0.22) & (b["red"] > 0.10) & ((a["ndvi"] - b["ndvi"]) > 0.30) & ((b["bsi"] - a["bsi"]) > 0.05)
lab, n = ndi.label(cand, structure=np.ones((3, 3))); size = np.bincount(lab.ravel()); keep = size >= 6; keep[0] = False; cand = keep[lab]
print("candidate pixels", int(cand.sum()), "patches", int(keep.sum()), flush=True)
Ly = S.load_layers(); d = np.load("models/tile_layers.npz"); folds = np.load("models/tile_lsm_folds.npz")
H, W = Ly.raw.shape; frac = np.zeros((H, W), "float32")
reproject(cand.astype("float32"), frac, src_transform=T20, src_crs=CRS, dst_transform=Ly.transform, dst_crs=CRS, resampling=Resampling.average)
cov = np.zeros((H, W), "float32"); reproject(np.ones(SH, "float32"), cov, src_transform=T20, src_crs=CRS, dst_transform=Ly.transform, dst_crs=CRS, resampling=Resampling.average)
inbox = cov > 0.99; lc = Ly.lc; slope = Ly.slope; elev = Ly.raw
terrain = inbox & (slope >= 15) & (elev < 2800) & ~np.isin(lc, (40, 50, 80, 90)) & (lc > 0)
scar = terrain & (frac >= 0.3); ctrl_pool = terrain & ~(ndi.binary_dilation(frac > 0, iterations=3))
print("scar cells (30 m)", int(scar.sum()), "area ha", round(scar.sum() * 0.09, 1), "of", int(terrain.sum()), "eligible cells", flush=True)
rows, cols = np.nonzero(scar); n_all = len(rows); cap = rng0 = np.random.default_rng(1)
if n_all > 20000: k0 = rng0.choice(n_all, 20000, replace=False); rows, cols = rows[k0], cols[k0]   # AUC on a 20000-cell sample
x = Ly.transform.c + (cols + .5) * 30; lon_q = (cols > 0)  # quadrant from cell centre
from pyproj import Transformer
ll = Transformer.from_crs(rasterio.crs.CRS.from_string("EPSG:32643"), "EPSG:4326", always_xy=True)
def quad(r, c):
    lon, lat = ll.transform(Ly.transform.c + (c + .5) * 30, Ly.transform.f - (r + .5) * 30); return (lat >= 32.5) * 2 + (lon >= 76.5)
rng = np.random.default_rng(0); cr, cc = np.nonzero(ctrl_pool); k = rng.choice(len(cr), min(len(rows) * 4, len(cr)), replace=False); cr, cc = cr[k], cc[k]
# match slope distribution: keep controls by weighted resampling on slope bins
bins = np.arange(15, 70, 5); sb = np.digitize(slope[rows, cols], bins); cb = np.digitize(slope[cr, cc], bins); sel = []
for bi in np.unique(sb):
    ci = np.where(cb == bi)[0]; need = int((sb == bi).sum()); 
    if len(ci): sel.append(rng.choice(ci, min(need, len(ci)), replace=False))
sel = np.concatenate(sel) if sel else np.array([], int); cr, cc = cr[sel], cc[sel]
qs, qc = quad(rows, cols), quad(cr, cc)
def hz(r, c, q):
    out = np.zeros(len(r), "float32")
    for qq in range(4):
        m = q == qq
        if m.any(): out[m] = folds[f"lsm_q{qq}"][r[m], c[m]]
    return out
hs, hc = hz(rows, cols, qs), hz(cr, cc, qc); auc = roc_auc_score(np.r_[np.ones(len(hs)), np.zeros(len(hc))], np.r_[hs, hc])
bs = [roc_auc_score(np.r_[np.ones(len(hs)), np.zeros(len(hc))], np.r_[rng.choice(hs, len(hs)), rng.choice(hc, len(hc))]) for _ in range(500)]
# scar cells are spatially clustered, so bootstrap over 1 km blocks as well
blk = (rows // 33) * 10000 + cols // 33; ub = np.unique(blk); bb = []
for _ in range(300):
    pick = rng.choice(ub, len(ub)); m = np.isin(blk, pick); 
    if m.sum() > 20: bb.append(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(len(hc))], np.r_[hs[m], hc]))
inv = np.zeros((H, W), bool)
try:
    import pandas as pd; df = pd.read_csv("data/raw/hp_landslides.csv"); lo, la = df["lon"].values, df["lat"].values; t = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True); X, Y = t.transform(lo, la)
    r_ = ((Ly.transform.f - Y) / 30).astype(int); c_ = ((X - Ly.transform.c) / 30).astype(int); ok = (r_ >= 0) & (r_ < H) & (c_ >= 0) & (c_ < W); inv[r_[ok], c_[ok]] = True
except Exception as e: print("inventory skipped", e)
near = ndi.distance_transform_edt(~inv) * 30 <= 300; near_s = float(near[rows, cols].mean()); near_c = float(near[cr, cc].mean())
res = dict(year=YEAR, scar_cells=int(n_all), scar_ha=round(n_all * 0.09, 1), scar_cells_sampled=int(len(rows)), control_cells=int(len(cr)), hazard_auc=round(float(auc), 3), auc_ci_cells=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
           auc_ci_blocks=[round(float(np.percentile(bb, 2.5)), 3), round(float(np.percentile(bb, 97.5)), 3)] if bb else None, mean_hazard_scar=round(float(hs.mean()), 3), mean_hazard_control=round(float(hc.mean()), 3),
           near_inventory_300m_scar=round(near_s, 3), near_inventory_300m_control=round(near_c, 3), scenes=[json.load(open(f"{FOL}/s2_{k}.json")) for k in KEYS])
print(json.dumps(res, indent=1)); os.makedirs("a10/results", exist_ok=True); json.dump(res, open(f"a10/results/scars_{YEAR}.json", "w"), indent=1)
np.savez_compressed(f"a10/results/scars_{YEAR}.npz", rows=rows.astype("int32"), cols=cols.astype("int32"), frac=frac[rows, cols].astype("float16"))
