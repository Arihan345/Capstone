"""A5 (rainfall part): does the A3 rainfall effect transfer to a region it was never trained on?
Leave-one-region-out over the dated rain-triggered events (same events, ERA5 cells, control days and model as a3_rain.py).
For each held-out region R (Uttarakhand is the headline): fit on every event outside R, test on events in R.
Score = matched AUC (how often the event day outranks its k control days; chance 0.5), rain+season against season-only on the same test events.
Admission rule as in A3: gain > 0 with a bootstrap interval above zero in a majority of control draws.
Usage: python a5/a5_rain_transfer.py            writes a5/results/rain_transfer.json and .csv"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a3"))
import a3_rain as A
GLC, HMA, RAIN = "data/raw/Global_Landslide_Catalog_Export_rows.csv", "data/raw/HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp", "data/raw/rain_era5_cells.json"
REGION = {"Uttarakhand": "Uttarakhand", "Himachal Pradesh": "Himachal Pradesh", "Kashmir": "Jammu and Kashmir", "Jammu and Kashmir": "Jammu and Kashmir", "Punjab": "Punjab and plains", "Haryana": "Punjab and plains", "Delhi": "Punjab and plains", "Uttar Pradesh": "Punjab and plains", "Ladakh": "Jammu and Kashmir"}

def events_with_region(max_acc_km=10.0):
    """Same filters as a3_rain.load_events, but keeps the administrative division of each event."""
    d = pd.read_csv(GLC); d["dt"] = pd.to_datetime(d.event_date, errors="coerce", format="mixed")
    d = d[(d.country_name == "India") & d.dt.notna() & d.landslide_trigger.isin(A.RAIN_TRIG)]
    ev = pd.DataFrame(dict(lat=d.latitude, lon=d.longitude, date=d.dt.dt.normalize(), acc=d.location_accuracy.map(A.acc_km), div=d.admin_division_name, src="GLC"))
    g = gpd.read_file(HMA); g = g[(g.ctry_name == "India") & g.ls_trig.isin(A.RAIN_TRIG)]; g["dt"] = pd.to_datetime(g.ev_date, errors="coerce"); g = g[g.dt.notna()]
    ev = pd.concat([ev, pd.DataFrame(dict(lat=g.latitude, lon=g.longitude, date=g.dt.dt.normalize(), acc=g.loc_accu.map(A.acc_km), div=g.div_name, src="HMA"))])
    ev = ev[ev.lat.between(A.BAND[0], A.BAND[1]) & ev.lon.between(A.BAND[2], A.BAND[3])]
    ev["cell"] = [A.cell_key(a, b) for a, b in zip(ev.lat, ev.lon)]
    ev = ev.drop_duplicates(subset=["cell", "date"]); ev = ev[ev.acc <= max_acc_km].reset_index(drop=True)
    ev["region"] = ev["div"].map(REGION).fillna("other")
    return ev

def transfer(ev, rain, region, k=10, seeds=5):
    rows = []
    for s in range(seeds):
        X, S, meta = A.build_strata(ev, rain, k=k, seed=s)
        meta = meta.merge(ev[["cell", "date", "region"]].drop_duplicates(["cell", "date"]), on=["cell", "date"], how="left")
        te = (meta.region == region).values; tr = ~te
        if te.sum() < 10 or tr.sum() < 40: return None
        L = np.log1p(X); mu, sd = L.reshape(-1, L.shape[2]).mean(0), L.reshape(-1, L.shape[2]).std(0) + 1e-9
        Zr = (L - mu) / sd; Zb = np.concatenate([Zr, S], 2)
        br, bs = A._fit(Zb[tr]), A._fit(S[tr]); a1, t1 = A.matched_scores(Zb[te], br); a0, t0 = A.matched_scores(S[te], bs); dd = a1 - a0; lo, hi = A.boot(dd, seed=s)
        rows.append(dict(region=region, seed=s, n_test=int(te.sum()), n_train=int(tr.sum()), auc_rain=float(a1.mean()), auc_season=float(a0.mean()), gain=float(dd.mean()), lo=lo, hi=hi, top1_rain=float(t1.mean()), top1_season=float(t0.mean())))
    return rows

if __name__ == "__main__":
    ev = events_with_region(); rain = A.load_rain(RAIN); print(len(ev), "events;", ev.region.value_counts().to_dict())
    allrows = []
    for reg in ["Uttarakhand", "Himachal Pradesh", "Jammu and Kashmir", "Punjab and plains"]:
        r = transfer(ev, rain, reg)
        if r is None: print(f"{reg}: too few events, skipped"); continue
        allrows += r
    df = pd.DataFrame(allrows); Path("a5/results").mkdir(parents=True, exist_ok=True); df.to_csv("a5/results/rain_transfer_seeds.csv", index=False)
    summ = {}
    for reg, g in df.groupby("region"):
        summ[reg] = dict(n_test=int(g.n_test.iloc[0]), auc_rain=float(g.auc_rain.mean()), auc_season=float(g.auc_season.mean()), gain=float(g.gain.mean()), gain_sd_over_seeds=float(g.gain.std(ddof=1)),
                         seeds_interval_above_zero=int((g.lo > 0).sum()), seeds=int(len(g)), top1_rain=float(g.top1_rain.mean()), top1_season=float(g.top1_season.mean()), transfers=bool((g.lo > 0).sum() > len(g) / 2))
        print(f"{reg:20s} n={summ[reg]['n_test']:3d}  season {summ[reg]['auc_season']:.3f}  rain+season {summ[reg]['auc_rain']:.3f}  gain {summ[reg]['gain']:+.3f} (sd {summ[reg]['gain_sd_over_seeds']:.3f})  interval>0 in {summ[reg]['seeds_interval_above_zero']}/{summ[reg]['seeds']}  transfers={summ[reg]['transfers']}")
    json.dump(dict(design="leave-one-region-out; fit on events outside the region, test on events inside it; same events, controls and model as a3_rain.py", regions=summ), open("a5/results/rain_transfer.json", "w"), indent=1)
