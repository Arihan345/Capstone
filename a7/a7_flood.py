"""A7: flood SCREENING index (not a trained model: there is no recorded-flood inventory for Himachal in the project data).
Cells score high when they are low above the nearest sizeable channel (height above nearest drainage, HAND), sit by a channel with a large contributing area, are flat and are wet by terrain (TWI).
Index = mean of the four ranks, 0 to 1. A rainfall scenario raises the stage a channel reaches, so the height that counts as 'reachable' grows with it.
Weak check only: AUC of the index for cells where JRC shows seasonal surface water (occurrence 1 to 49%) against cells with none, outside permanent water. This shows the index finds river-adjacent ground; it does not validate flood depth or damage.
Usage: PYTHONPATH=. python a7/a7_flood.py   (writes models/flood_index.npz and a7/results/flood_check.json)"""
import sys, json, numpy as np
sys.path[:0] = ["a1", "."]
import a1_rsf as S
from src import features as F, config as C
from scipy import ndimage as ndi
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import rasterio
from rasterio.warp import reproject, Resampling

def compute(Ly, chan_cells=2000):
    dem = np.nan_to_num(Ly.raw).astype("float64"); acc = F.flow_accumulation(dem); ch = acc > chan_cells                    # channels: more than 1.8 km2 draining to the cell
    dist, idx = ndi.distance_transform_edt(~ch, return_indices=True); hand = np.clip(dem - dem[idx[0], idx[1]], 0, None); area_n = np.log1p(acc[idx[0], idx[1]])
    sl = Ly.slope; tw = F.twi(acc, sl)
    return dict(acc=acc.astype("float32"), hand=hand.astype("float32"), area_near=area_n.astype("float32"), dist_chan=(dist * 30).astype("float32"), twi=tw.astype("float32"), slope=sl.astype("float32"))
H_REF = 6.0     # PLACEHOLDER: height above the nearest channel (m) that a typical monsoon day can reach
def index(c, stage_scale=1.0):
    """stage_scale > 1 is a heavier-rain scenario: channels rise, so higher ground is within reach. Returns 0..1 (rank average)."""
    r = lambda a: rankdata(a.ravel()).reshape(a.shape) / a.size
    reach = np.clip(1.0 - c["hand"] / (H_REF * max(stage_scale, 1e-6)), 0, 1)      # absolute, so the rainfall scenario changes the layer (a rank of hand/scale would not change at all)
    return ((reach + r(c["area_near"]) + r(-c["slope"]) + r(c["twi"])) / 4).astype("float32")
if __name__ == "__main__":
    Ly = S.load_layers(); H, W = Ly.raw.shape; c = compute(Ly); fi = index(c)
    np.savez_compressed("models/flood_index.npz", acc=c["acc"], hand=c["hand"], area_near=c["area_near"], twi=c["twi"], dist_chan=c["dist_chan"], index=fi)
    occ = np.zeros((H, W), "uint8")
    with rasterio.open("data/raw/hp_gsw.tif") as s: reproject(rasterio.band(s, 1), occ, src_transform=s.transform, src_crs=s.crs, dst_transform=Ly.transform, dst_crs=C.CRS, resampling=Resampling.nearest)
    pos = (occ >= 1) & (occ < 50); neg = (occ == 0); near_perm = ndi.binary_dilation(occ >= 50, iterations=3); pos &= ~near_perm; neg &= ~near_perm
    rng = np.random.default_rng(0); pi = np.flatnonzero(pos.ravel()); ni = np.flatnonzero(neg.ravel()); ni = rng.choice(ni, size=min(len(pi), len(ni)), replace=False); pi = rng.choice(pi, size=min(len(pi), 200000), replace=False); ni = ni[:len(pi)]
    y = np.r_[np.ones(len(pi)), np.zeros(len(ni))]; out = {"seasonal_water_cells": int(pos.sum()), "AUC_index": float(roc_auc_score(y, np.r_[fi.ravel()[pi], fi.ravel()[ni]]))}
    for k in ("hand", "area_near", "twi"): v = c[k]; out["AUC_" + k + ("_neg" if k == "hand" else "")] = float(roc_auc_score(y, np.r_[(-v if k == "hand" else v).ravel()[pi], (-v if k == "hand" else v).ravel()[ni]]))
    out["AUC_slope_neg"] = float(roc_auc_score(y, np.r_[(-c["slope"]).ravel()[pi], (-c["slope"]).ravel()[ni]])); out["share_of_tile_index_gt_0.8"] = float((fi > 0.8).mean()); out["note"] = "weak proxy label: JRC seasonal surface water; index is a screening score, not a flood-depth model"
    json.dump(out, open("a7/results/flood_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
