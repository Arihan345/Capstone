"""A10: scar labels from consecutive same-date November Sentinel-2 scenes (2021..2025 -> up to 4 pairs), on the 30 m project grid, for training and testing the hazard model.
Per pair: 20 m NDVI/bare-soil change (vegetated before, bare and bright after, scene-classification valid in both), patch >= 6 pixels, then 30 m cells with scar fraction >= 0.3, slope >= 15, elevation < 2800 m,
not cropland, built-up, water or wetland. Labels from all pairs are combined; a cell is 'observed' where at least one pair had valid, cloud-free pixels (negatives are drawn only from observed cells).
Checks: harmonisation (scenes with a +1000 reflectance offset are corrected), per-pair counts, share of scars within 30 m of an OSM road (construction cuts also look like scars; reported, not removed).
Usage: PYTHONPATH=. python a10/a10_scar_labels.py <folder> <scene key> <scene key> ...    e.g.  data/sentinel 2021_post 2022_post 2023_post 2024_post 2025_post
Output: a10/results/scar_labels.npz (scar, observed, pair, patch on the 30 m grid as sparse arrays) and scar_labels.json"""
import sys, os, json, numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
sys.path.insert(0, "a1")
import a1_rsf as S
FOL = sys.argv[1]; KEYS = sys.argv[2:]
Ly = S.load_layers(); H, W = Ly.raw.shape; CRS = rasterio.crs.CRS.from_epsg(32643)

def read(key, band, shape=None):
    with rasterio.open(f"{FOL}/s2_{key}_{band}.tif") as s:
        a = s.read(1) if shape is None or s.shape == shape else s.read(1, out_shape=shape, resampling=Resampling.average)
        return a.astype("float32"), s.transform, s.shape

def indices(key, shape):
    scl = rasterio.open(f"{FOL}/s2_{key}_scl.tif").read(1); b = {n: read(key, n, shape)[0] for n in ("blue", "red", "nir", "swir16", "swir22")}
    off = 1000.0 if np.percentile(b["red"][b["red"] > 0], 1) >= 900 else 0.0       # processing baseline 04.00 adds +1000; these Earth Search files normally do not
    b = {k: np.clip((v - off) / 10000.0, 0, 1.5) for k, v in b.items()}
    ndvi = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 1e-6); n1, n2 = b["swir16"] + b["red"], b["nir"] + b["blue"]; bsi = (n1 - n2) / (n1 + n2 + 1e-6)
    far = lambda bad, px: ndi.distance_transform_edt(~bad) > px          # True where farther than px pixels (20 m) from the bad class
    near_bad = ~(far(np.isin(scl, (0, 1, 6, 8, 9, 10, 11)), 10) & far(scl == 3, 6))   # nodata, saturated, water, cloud, cirrus, snow within 200 m; cloud shadow within 120 m
    return dict(ndvi=ndvi, bsi=bsi, red=b["red"], blue=b["blue"], nir=b["nir"], valid=np.isin(scl, (4, 5)) & ~near_bad, offset=off)

def to30(mask20, T, shape):
    out = np.zeros((H, W), "float32"); reproject(mask20.astype("float32"), out, src_transform=T, src_crs=CRS, dst_transform=Ly.transform, dst_crs=CRS, resampling=Resampling.average); return out

terrain_ok = (Ly.slope >= 15) & (Ly.raw < 2800) & ~np.isin(Ly.lc, (40, 50, 80, 90)) & (Ly.lc > 0)
scar_any = np.zeros((H, W), bool); observed = np.zeros((H, W), bool); pair_id = np.zeros((H, W), np.int8); stats = []
for i, (ka, kb) in enumerate(zip(KEYS[:-1], KEYS[1:]), start=1):
    _, T, shape = read(ka, "swir16"); A, Bm = indices(ka, shape), indices(kb, shape)
    vv = (A["valid"] & Bm["valid"]).astype("float32"); dN = np.where(vv > 0, A["ndvi"] - Bm["ndvi"], 0.0).astype("float32")
    bg = ndi.uniform_filter(dN, 51) / np.maximum(ndi.uniform_filter(vv, 51), 0.05)         # 1 km neighbourhood mean change: year-to-year leaf-fall differences move whole hillsides together
    cand = A["valid"] & Bm["valid"] & ((dN - bg) > 0.25) & (A["ndvi"] > 0.40) & (A["nir"] > 0.20) & (Bm["ndvi"] < 0.28) & (Bm["red"] > 0.10) & (Bm["blue"] < 0.18) & ((A["ndvi"] - Bm["ndvi"]) > 0.25) & ((Bm["bsi"] - A["bsi"]) > 0.03)
    cand = ndi.binary_closing(cand, structure=np.ones((3, 3), bool))        # bridge speckle inside one failure
    lab, n = ndi.label(cand, structure=np.ones((3, 3))); sz = np.bincount(lab.ravel()); wid = ndi.maximum(ndi.distance_transform_edt(cand), lab, np.arange(n + 1))
    keep = (sz >= 6) & (wid >= 2.0); keep[0] = False
    for j in np.where(keep)[0]:                                                  # elongated patches (tracks, new roads, river bars): axis ratio above 3.5
        yy, xx = np.nonzero(lab == j) if sz[j] < 5000 else (None, None)
        if yy is not None and len(yy) > 2:
            ev = np.linalg.eigvalsh(np.cov(np.c_[yy, xx].T)); keep[j] = bool(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)) <= 3.5)
    cand = keep[lab]        # patch needs a core at least 2 pixels (40 m) from its edge: tracks and new roads are 1-2 pixels wide
    both = to30((A["valid"] & Bm["valid"]), T, shape); cov = to30(np.ones(shape, bool), T, shape)
    obs = (cov > 0.99) & (both > 0.7) & terrain_ok; frac = to30(cand, T, shape); sc = obs & (frac >= 0.3)
    scar_any |= sc; observed |= obs; pair_id[sc & (pair_id == 0)] = i
    stats.append(dict(pair=f"{ka}->{kb}", offsets=[A["offset"], Bm["offset"]], valid_share_before=round(float(A["valid"].mean()), 3), valid_share_after=round(float(Bm["valid"].mean()), 3), patches_20m=int(keep.sum()), scar_cells=int(sc.sum()), scar_ha=round(float(sc.sum() * 0.09), 1), observed_cells=int(obs.sum())))
    print(stats[-1], flush=True)
lab30, npatch = ndi.label(scar_any, structure=np.ones((3, 3)))
from pyproj import Transformer
import pandas as pd
roads_note = None
try:
    import a1_roadnet as RN
    net = RN.RoadNet("data/raw/osm_roads_tile.json"); rr = np.zeros((H, W), bool)
    for w in net.ways:
        ll = np.array(w["coords"]); t = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True); x, y = t.transform(ll[:, 0], ll[:, 1])
        r_ = ((Ly.transform.f - np.array(y)) / 30).astype(int); c_ = ((np.array(x) - Ly.transform.c) / 30).astype(int); ok = (r_ >= 0) & (r_ < H) & (c_ >= 0) & (c_ < W); rr[r_[ok], c_[ok]] = True
    near = ndi.distance_transform_edt(~rr) * 30 <= 30; roads_note = dict(scar_within_30m_of_road=round(float(near[scar_any].mean()), 3), observed_within_30m_of_road=round(float(near[observed].mean()), 3))
except Exception as e: print("roads skipped", e)
r, c = np.nonzero(scar_any)
res = dict(keys=KEYS, pairs=stats, scar_cells=int(scar_any.sum()), scar_ha=round(float(scar_any.sum() * 0.09), 1), patches=int(npatch), observed_cells=int(observed.sum()), roads=roads_note)
print(json.dumps(res, indent=1)); os.makedirs("a10/results", exist_ok=True); json.dump(res, open("a10/results/scar_labels.json", "w"), indent=1)
ro, co = np.nonzero(observed)
np.savez_compressed("a10/results/scar_labels.npz", rows=r.astype("int32"), cols=c.astype("int32"), pair=pair_id[r, c], patch=lab30[r, c].astype("int32"), obs_rows=ro.astype("int32"), obs_cols=co.astype("int32"))
