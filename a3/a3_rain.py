"""A3: rainfall-coupled landslide hazard, learned from dated events.

Design (case-crossover): each dated, rain-triggered landslide is one CASE. For the same 0.25-degree ERA5 cell we draw CONTROL days from the same season
(+-45 days of the year, never within 7 days of any recorded event in that cell). Place and season are therefore held fixed, and only the rainfall of the
days before the event can explain why the event happened on that day. A conditional logistic model (one case against K controls) gives the rainfall effect.
Test: train on events up to a split year, test on later events, scored by how often the case day outranks its control days (matched AUC),
against a seasonal-only model. Coupling: logit p' = logit p_static + beta.(x_scenario - x_reference), i.e. the fitted odds ratio of the scenario rainfall
against a typical monsoon day, applied to the static susceptibility map.

Honest limits (written into the output): ERA5 is 0.25 degrees (~25 km), event dates and locations in the catalogue are imprecise,
the static map is on a different footing from this relative-odds shift, and events are news-reported so they cluster near people and roads.
Usage:  python a3_rain.py [--max-acc-km 10] [--split-year 2013] [--k 10]"""
import json, sys, argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import logsumexp, expit, logit
RAIN_TRIG = {"rain", "downpour", "continuous_rain", "monsoon", "tropical_cyclone"}
FEATS = ["d0", "d1", "s3", "s7", "s14", "s30"]            # ln(1+mm): event day, day before, 3, 7, 14, 30 day totals ending on the event day
BAND = (28, 35, 73, 81)                                    # lat0, lat1, lon0, lon1: Himalayan band with dated events
def acc_km(s):
    s = str(s).lower()
    if s == "exact": return 0.1
    try: return float(s.replace("km", ""))
    except ValueError: return np.nan
def cell_key(lat, lon): return f"{round(lat * 4) / 4:.2f}_{round(lon * 4) / 4:.2f}"

def load_events(glc_csv, hma_shp=None, max_acc_km=10.0):
    d = pd.read_csv(glc_csv); d["dt"] = pd.to_datetime(d.event_date, errors="coerce", format="mixed")
    d = d[(d.country_name == "India") & d.dt.notna() & d.landslide_trigger.isin(RAIN_TRIG)]
    ev = pd.DataFrame(dict(lat=d.latitude, lon=d.longitude, date=d.dt.dt.normalize(), acc=d.location_accuracy.map(acc_km), src="GLC"))
    if hma_shp and Path(hma_shp).exists():
        import geopandas as gpd
        g = gpd.read_file(hma_shp); g = g[(g.ctry_name == "India") & g.ls_trig.isin(RAIN_TRIG)]; g["dt"] = pd.to_datetime(g.ev_date, errors="coerce")
        g = g[g.dt.notna()]; ev = pd.concat([ev, pd.DataFrame(dict(lat=g.latitude, lon=g.longitude, date=g.dt.dt.normalize(), acc=g.loc_accu.map(acc_km), src="HMA"))])
    ev = ev[(ev.lat.between(BAND[0], BAND[1])) & (ev.lon.between(BAND[2], BAND[3]))]
    ev["cell"] = [cell_key(a, b) for a, b in zip(ev.lat, ev.lon)]
    ev = ev.drop_duplicates(subset=["cell", "date"])                  # one event per cell and day; the HMA catalogue repeats GLC rows
    return ev[ev.acc <= max_acc_km].reset_index(drop=True)

def load_rain(path):
    """{cell: DataFrame(date index, columns FEATS) with ln(1+mm) features and the raw daily series 'mm'}"""
    raw = json.load(open(path)); out = {}
    for k, v in raw.items():
        mm = pd.Series(v["mm"], index=pd.date_range(v["start"], periods=len(v["mm"]), freq="D"), dtype=float).fillna(0.0).clip(lower=0)
        a = mm.values; cs = np.r_[0, np.cumsum(a)]
        def ssum(w): return np.r_[np.full(w - 1, np.nan), cs[w:] - cs[:-w]]
        f = pd.DataFrame({"d0": a, "d1": np.r_[np.nan, a[:-1]], "s3": ssum(3), "s7": ssum(7), "s14": ssum(14), "s30": ssum(30)}, index=mm.index)
        out[k] = f
    return out

def build_strata(ev, rain, k=10, window=45, exclude=7, seed=0):
    """One stratum per event: row 0 is the case day, rows 1..k are control days. Returns raw (not logged) features, seasonal terms and metadata."""
    rng = np.random.default_rng(seed); X, S, meta = [], [], []
    ev_days = ev.groupby("cell").date.apply(lambda s: set(s)).to_dict()
    for r in ev.itertuples():
        f = rain.get(r.cell)
        if f is None or r.date not in f.index or f.loc[r.date].isna().any(): continue
        doy = f.index.dayofyear.values; dd = np.abs(doy - r.date.dayofyear); dd = np.minimum(dd, 365 - dd)
        near = np.zeros(len(f), bool)
        for t in ev_days[r.cell]: near |= np.abs((f.index - t).days) <= exclude
        ok = (dd <= window) & ~near & ~f.isna().any(axis=1).values
        cand = np.where(ok)[0]
        if len(cand) < k: continue
        pick = rng.choice(cand, k, replace=False); idx = [f.index.get_loc(r.date)] + list(pick)
        X.append(f.iloc[idx][FEATS].values); d_ = f.index[idx].dayofyear.values
        S.append(np.c_[np.cos(2 * np.pi * d_ / 365.25), np.sin(2 * np.pi * d_ / 365.25)]); meta.append((r.cell, r.date.year, r.date, r.acc, r.src))
    return np.array(X), np.array(S), pd.DataFrame(meta, columns=["cell", "year", "date", "acc", "src"])

def _fit(Z, l2=1e-2):
    """Conditional logit. Z: (n, k+1, p), case in column 0."""
    n, K1, p = Z.shape
    def f(b):
        s = Z @ b; lse = logsumexp(s, axis=1); w = np.exp(s - lse[:, None])
        ll = (s[:, 0] - lse).sum(); g = (Z[:, 0, :] - (w[:, :, None] * Z).sum(1)).sum(0)
        return -ll + l2 * b @ b, -g + 2 * l2 * b
    return minimize(f, np.zeros(p), jac=True, method="L-BFGS-B").x

def matched_scores(Z, b):
    s = Z @ b; lo = (s[:, 1:] < s[:, [0]]).sum(1) + 0.5 * (s[:, 1:] == s[:, [0]]).sum(1)
    return lo / (Z.shape[1] - 1), (s[:, 0] > s[:, 1:].max(1)).astype(float)       # matched AUC per stratum, top-1 hit per stratum

def boot(v, n=2000, seed=0): 
    b = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def fit_and_test(X, S, meta, split_year=2013):
    L = np.log1p(X); n, K1, _ = L.shape
    mu, sd = L.reshape(-1, L.shape[2]).mean(0), L.reshape(-1, L.shape[2]).std(0) + 1e-9
    Zr = (L - mu) / sd; Zs = S; Zb = np.concatenate([Zr, Zs], 2)
    tr = (meta.year <= split_year).values; te = ~tr; res = {"n_events": int(n), "n_train": int(tr.sum()), "n_test": int(te.sum()), "chance_auc": 0.5, "chance_top1": 1 / K1}
    out = {}
    for name, Z in (("seasonal only", Zs), ("rainfall + seasonal", Zb), ("rainfall only (confounded with season; reference only)", Zr)):
        if tr.sum() < 20 or te.sum() < 10: out[name] = None; continue
        b = _fit(Z[tr]); auc, top = matched_scores(Z[te], b); lo, hi = boot(auc)
        out[name] = dict(test_auc=float(auc.mean()), auc_ci=[lo, hi], test_top1=float(top.mean()), beta=dict(zip((FEATS if name.startswith("rainfall only") else FEATS + ["cos_doy", "sin_doy"] if name == "rainfall + seasonal" else ["cos_doy", "sin_doy"]), map(float, b))))
    res["temporal_split"] = out
    if out.get("rainfall + seasonal") and out.get("seasonal only"):         # does rainfall add anything once season is accounted for? paired over the same test events
        bs = _fit(Zs[tr]); br = _fit(Zb[tr]); a1, _ = matched_scores(Zb[te], br); a0, _ = matched_scores(Zs[te], bs); dd = a1 - a0; lo, hi = boot(dd)
        res["rain_gain_over_seasonal"] = dict(auc_gain=float(dd.mean()), ci=[lo, hi], adds_information=bool(lo > 0))
    # leave-one-year-out, as a check that one split year is not driving the result
    yrs = sorted(meta.year.unique()); loyo = []
    for y in yrs:
        t, v = (meta.year != y).values, (meta.year == y).values
        if v.sum() < 5 or t.sum() < 30: continue
        b = _fit(Zb[t]); a, _ = matched_scores(Zb[v], b); b0 = _fit(Zs[t]); a0, _ = matched_scores(Zs[v], b0); loyo.append((int(y), int(v.sum()), float(a.mean()), float(a0.mean())))
    res["leave_one_year_out"] = [dict(year=y, n=m, auc_rain=a, auc_seasonal=a0) for y, m, a, a0 in loyo]
    bfull = _fit(Zb); res["final_beta_rain_adjusted_for_season"] = dict(zip(FEATS + ["cos_doy", "sin_doy"], map(float, bfull)))
    return res, dict(mu=mu, sd=sd, beta=bfull[:len(FEATS)])            # only the rainfall coefficients enter the coupling; the seasonal terms cancel against a same-season reference

def scenarios(rain, months=(6, 7, 8, 9)):
    """Data-anchored scenarios: monsoon days whose event-day rainfall sits at a percentile, with the median of their other features."""
    F = pd.concat([f[f.index.month.isin(months)] for f in rain.values()]).dropna(); out = {"typical monsoon day": F[FEATS].median().to_dict()}
    for q in (0.90, 0.95, 0.99):
        lo, hi = F.d0.quantile(q - 0.01), F.d0.quantile(min(q + 0.01, 1.0)); sub = F[(F.d0 >= lo) & (F.d0 <= hi)]
        out[f"heavy day (p{int(q*100)} of monsoon days)"] = sub[FEATS].median().to_dict()
    for q in (0.95, 0.99):
        lo, hi = F.s7.quantile(q - 0.01), F.s7.quantile(min(q + 0.01, 1.0)); sub = F[(F.s7 >= lo) & (F.s7 <= hi)]
        out[f"wet week (p{int(q*100)} of 7-day totals)"] = sub[FEATS].median().to_dict()
    return out

class RainModel:
    def __init__(self, mu, sd, beta, x_ref, enabled=True): self.mu, self.sd, self.beta, self.x_ref, self.enabled = np.asarray(mu), np.asarray(sd), np.asarray(beta), np.asarray(x_ref), enabled
    def delta_logit(self, raw):
        if not self.enabled: return 0.0       # admission gate: rainfall did not improve held-out prediction, so the static map is left unchanged
        x = (np.log1p(np.array([raw[f] for f in FEATS], float)) - self.mu) / self.sd; return float(self.beta @ (x - self.x_ref))
    def apply(self, p, delta): return expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + delta)
    def scale_heavy(self, raw, mult): return {k: v * mult for k, v in raw.items()}      # crude future-climate lever; replace by CMIP6 deltas when available
    def to_json(self): return dict(enabled=self.enabled, feats=FEATS, mu=self.mu.tolist(), sd=self.sd.tolist(), beta=self.beta.tolist(), x_ref=self.x_ref.tolist())
    @staticmethod
    def from_json(d): return RainModel(d["mu"], d["sd"], d["beta"], d["x_ref"], d.get("enabled", True))

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--glc", default="data/raw/Global_Landslide_Catalog_Export_rows.csv"); ap.add_argument("--hma", default="data/raw/HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp")
    ap.add_argument("--rain", default="data/raw/rain_era5_cells.json"); ap.add_argument("--max-acc-km", type=float, default=10.0); ap.add_argument("--split-year", type=int, default=2013)
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--out", default="models/rain_model.json"); a = ap.parse_args(argv)
    ev = load_events(a.glc, a.hma, a.max_acc_km); rain = load_rain(a.rain); print(len(ev), "dated rain-triggered events after the accuracy filter;", len(rain), "rainfall cells")
    runs = []
    for s in range(a.seeds):                                          # seeds change which control days are drawn
        X, S, meta = build_strata(ev, rain, k=a.k, seed=s)
        if len(X) < 40: raise SystemExit(f"only {len(X)} usable events; fetch more rainfall cells or relax --max-acc-km")
        res, fit = fit_and_test(X, S, meta, a.split_year); res["seed"] = s; runs.append(res)
    def pick(name, key): return [r["temporal_split"][name][key] for r in runs if r["temporal_split"].get(name)]
    summ = {n: dict(auc_mean=float(np.mean(pick(n, "test_auc"))), auc_sd_over_seeds=float(np.std(pick(n, "test_auc"), ddof=1)), top1_mean=float(np.mean(pick(n, "test_top1")))) for n in ("seasonal only", "rainfall + seasonal", "rainfall only (confounded with season; reference only)") if pick(n, "test_auc")}
    # final model on all events (first seed's controls), reference = typical monsoon day
    X, S, meta = build_strata(ev, rain, k=a.k, seed=0); res, fit = fit_and_test(X, S, meta, a.split_year)
    sc = scenarios(rain); xref = (np.log1p(np.array([sc["typical monsoon day"][f] for f in FEATS])) - fit["mu"]) / fit["sd"]
    gains = [r["rain_gain_over_seasonal"] for r in runs if "rain_gain_over_seasonal" in r]; enabled = bool(gains) and sum(g["adds_information"] for g in gains) > len(gains) / 2
    rm = RainModel(fit["mu"], fit["sd"], fit["beta"], xref, enabled); table = {k: dict(raw_mm={f: round(v, 1) for f, v in raw.items()}, delta_logit=rm.delta_logit(raw), odds_ratio=float(np.exp(rm.delta_logit(raw)))) for k, raw in sc.items()}
    out = dict(settings=vars(a), coupling_enabled=enabled, n_events=int(len(X)), temporal_summary=summ, seeds=[r for r in runs], model=rm.to_json(), scenarios=table,
               limits=["ERA5 is ~25 km; local cloudburst rainfall is not resolved", "catalogue dates and places are imprecise (news reports)", "events cluster near people and roads", "odds ratios are relative to a typical monsoon day and are applied to a static map; they are not calibrated probabilities"])
    Path(a.out).parent.mkdir(exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    print("\nTemporal split (train <=", a.split_year, ") matched AUC, chance = 0.5; mean over", a.seeds, "control draws")
    gains = [r["rain_gain_over_seasonal"] for r in runs if "rain_gain_over_seasonal" in r]
    if gains: print(f"  rainfall gain over seasonal-only: {np.mean([g['auc_gain'] for g in gains]):+.3f} AUC; interval excludes 0 in {sum(g['adds_information'] for g in gains)} of {len(gains)} control draws")
    for n, v in summ.items(): print(f"  {n[:40]:40s} AUC {v['auc_mean']:.3f} +- {v['auc_sd_over_seeds']:.3f}   top-1 {v['top1_mean']:.3f} (chance {1/(a.k+1):.3f})")
    print("\nScenario odds ratios vs a typical monsoon day:")
    for k, v in table.items(): print(f"  {k:36s} OR {v['odds_ratio']:.2f}   mm {v['raw_mm']}")
    print("coupling enabled (rainfall improves held-out prediction over season alone):", enabled); print("wrote", a.out)
if __name__ == "__main__": main()
