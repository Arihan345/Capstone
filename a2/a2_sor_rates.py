"""Builds data/raw/pwd_rates.json for a2_eval.py --rates: the A2 lifecycle rates in Rs MILLION, from HP PWD Schedule of Rates 2020 (user-checked: unchanged in 2026) and the HP Memoranda of Damages 2020-2026.
Derived: cBase = SOR pavement Rs 12.58 M/km + 2,000 m3/km easy-ground formation at Rs 131/m3 (assumed volume); cEarth = SOR ordinary-rock excavation Rs 235/m3 x m3 per A2 earthwork-index unit (regression of A8 cut+fill m3 on the A2 index over the 108 cached routes);
cStruct = SOR slab culvert Rs 0.79 M (assumed 4 m span); rEv = repair per event: debris Rs 173.40/m3 (2025 memorandum) x 1,000 m3 (assumed: GSI median polygon 667 m2 x 1.5 m) + MDR restoration Rs 1.25 lakh/km (2025 norm);
rho = events per km-year at hazard 1, calibrated so rho x mean hazard along real roads x rEv equals the claimed mean PWD disaster loss per km of non-NH network (Rs 1,320 Cr/yr / 39,102 km = Rs 0.338 M/km/yr, an UPPER bound: all causes, claims not spend); a lower variant scales it by 0.147 (2025 norm-eligible share 441.86/3,009.86).
NOT from SOR or memoranda (kept at the placeholder ratio to cBase): cGrade, cHard, mAnn, cClose, cUser. They are flagged in the file."""
import sys, json, pickle, numpy as np
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "a8", "."]
import twin as TW, a2_lifecycle as L, a8_cost as AC
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); routes = pickle.load(open("a8/results/routes.pkl", "rb")); zs = AC.ndi.uniform_filter(T.Ly.raw.astype("float32"), size=5)
idx, vol, pm = [], [], []; cur = -1
for r in routes:
    if r["quad"] != cur: cur = r["quad"]; p = folds[f"lsm_q{cur}"].astype("float32")
    m = L.path_metrics(T.Ly, r["xy"], p); c = AC.cost2(T.Ly, r["xy"], zs=zs); idx.append(m["earthwork_index"]); vol.append(c["cut_m3"] + c["fill_m3"])
    if r["name"] == "Real road": pm.append(m["mean_p"])
idx, vol = np.array(idx), np.array(vol); m3_per_unit = float((idx * vol).sum() / (idx * idx).sum()); r2 = float(np.corrcoef(idx, vol)[0, 1] ** 2); pbar = float(np.mean(pm))
cBase = 12.58 + 2000 * 131.05 / 1e6; cEarth = m3_per_unit * 235.05 / 1e6; cStruct = 0.7903; rEv = 1000 * 173.40 / 1e6 + 0.125
loss = 1320.6e2 / 39102; rho = loss / (pbar * rEv)   # Rs M per km-year; 1 Cr = 10 M, so 1,320.6 Cr = 13,206 M
loss = 13206.0 / 39102; rho = loss / (pbar * rEv); ratio = lambda k: L.RATES[k] / L.RATES["cBase"] * cBase
out = dict(_unit="Rs million; SOR 2020 rates and HP memoranda 2020-2026; see a2/a2_sor_rates.py. Entries marked ASSUMED-RATIO keep the placeholder ratio to cBase and are not sourced.",
           cBase=round(cBase, 4), cEarth=round(cEarth, 5), cStruct=cStruct, cGrade=round(ratio("cGrade"), 3), cHard=round(ratio("cHard"), 2), mAnn=round(ratio("mAnn"), 4), rho=round(rho, 4), rEv=round(rEv, 4), cClose=round(L.RATES["cClose"] / L.RATES["rEv"] * rEv, 4), cUser=round(ratio("cUser"), 4), kUserGrade=5.0, traffic=1.0, disc=0.08, years=30,
           _assumed_ratio=["cGrade", "cHard", "mAnn", "cClose", "cUser"], _calibration=dict(m3_per_earthwork_index_unit=round(m3_per_unit, 1), regression_r2=round(r2, 3), mean_hazard_real_roads=round(pbar, 4), claimed_loss_Rs_M_per_km_year=round(loss, 4), rho_lower_variant=round(rho * 0.147, 4)))
json.dump(out, open("data/raw/pwd_rates.json", "w"), indent=1); print(json.dumps(out, indent=1))
