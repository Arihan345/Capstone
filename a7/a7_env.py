"""A7: environment and sustainability indicators of one alignment (screening level).
 prot_km        km inside OSM protected areas (national parks, sanctuaries)
 tree_ha        forest cleared = km through WorldCover tree cover x CORRIDOR_M (clearing width, a PLACEHOLDER of 12 m)
 carbon_tC      tree_ha x C_PER_HA (100 tC per ha, a generic placeholder, not a measured Himalayan stock)
 wet_km, crop_km  km through water/wetland (classes 80, 90) and cropland (40)
 spoil_index    the A2 earthwork index (relative; cut-and-fill driven by cross-slope)
 env_index      prot_km x 5 + tree_ha x 1 + wet_km x 3 + crop_km x 1 + spoil_index x 0.5. These weights are PROJECT CHOICES for one comparable score; the components are reported separately because the weights are not a standard."""
import numpy as np
CORRIDOR_M, C_PER_HA = 12.0, 100.0; W = dict(prot=5.0, tree=1.0, wet=3.0, crop=1.0, spoil=0.5)
def assess(Ly, prot, pts, earthwork_index):
    c = np.clip(((pts[:, 0] - Ly.transform.c) / 30).astype(int), 0, Ly.raw.shape[1] - 1); r = np.clip(((Ly.transform.f - pts[:, 1]) / 30).astype(int), 0, Ly.raw.shape[0] - 1)
    km = np.maximum(np.hypot(*np.diff(pts, axis=0).T), 1e-6) / 1000; r1, c1 = r[1:], c[1:]; lc = Ly.lc[r1, c1]
    prot_km = float(km[prot[r1, c1]].sum()); tree_km = float(km[lc == 10].sum()); tree_ha = tree_km * 1000 * CORRIDOR_M / 1e4
    wet_km = float(km[(lc == 80) | (lc == 90)].sum()); crop_km = float(km[lc == 40].sum())
    idx = W["prot"] * prot_km + W["tree"] * tree_ha + W["wet"] * wet_km + W["crop"] * crop_km + W["spoil"] * earthwork_index
    return dict(prot_km=prot_km, tree_km=tree_km, tree_ha=tree_ha, carbon_tC=tree_ha * C_PER_HA, wet_km=wet_km, crop_km=crop_km, spoil_index=float(earthwork_index), env_index=float(idx))
