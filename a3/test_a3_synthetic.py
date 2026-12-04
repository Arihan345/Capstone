"""Self-test of the A3 estimator on SYNTHETIC rainfall (never used for results). Plants a known rainfall effect on event days and checks the model
recovers it (AUC well above 0.5) and, with no planted effect, does not invent one (AUC near 0.5). Usage: python a3/test_a3_synthetic.py"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "a3"); import a3_rain as A
ev = A.load_events("data/raw/Global_Landslide_Catalog_Export_rows.csv", "data/raw/HMA_LS_Cat_2-20261012_200950/HMA_LS_Cat_point_v02.0.shp", 10.0)
if len(ev) == 0: ev = A.load_events("data/raw/Global_Landslide_Catalog_Export_rows.csv", "data/raw/hma/HMA_LS_Cat_point_v02.0.shp", 10.0)
print(len(ev), "events")
def synth(plant, seed=0):
    rng = np.random.default_rng(seed); days = pd.date_range("2006-12-01", "2018-12-31"); doy = days.dayofyear.values
    mon = np.exp(-0.5 * ((doy - 205) / 35.0) ** 2); out = {}
    for cell in ev.cell.unique():
        la, lo = map(float, cell.split("_")); p_wet = 0.08 + 0.6 * mon; a = rng.gamma(0.7, 9.0 * (0.4 + 2 * mon)) * (rng.random(len(days)) < p_wet)
        if plant:
            for t in ev[ev.cell == cell].date:
                i = (t - days[0]).days
                if 1 <= i < len(days): a[i] += rng.gamma(2.0, 22.0); a[i - 1] += rng.gamma(1.5, 12.0)
        out[cell] = dict(lat=la, lon=lo, start="2006-12-01", mm=a.round(1).tolist())
    return out
for plant in (True, False):
    json.dump(synth(plant), open("data/raw/rain_synth.json", "w"))
    print("\n=== planted effect:" , plant)
    A.main(["--rain", "data/raw/rain_synth.json", "--out", "models/rain_model_synth.json", "--seeds", "3", "--glc", "data/raw/Global_Landslide_Catalog_Export_rows.csv", "--hma", "data/raw/hma/HMA_LS_Cat_point_v02.0.shp"])
