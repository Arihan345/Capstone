"""Packs the integrated results for the console: site/twin_data.json. Usage: python a7/a7_export.py"""
import json, os
LAB = {"baseline": "Typical monsoon day (baseline)", "p95": "Heavy day (95th percentile)", "p90": "Heavy day (90th percentile)", "p99": "Extreme day (99th percentile)", "p95_2050": "Heavy day (95th percentile) with 2050 climate-model scaling (CMIP6 ensemble)"}
sc = {}
for k in ("baseline", "p90", "p95", "p99", "p95_2050"):
    f = "a7/results/twin_report.json" if k == "baseline" else f"a7/results/twin_report_{k}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); keep = ("Shortest", "Hand-set", "Learned (A1)")
    for p in r["pairs"]:
        O = list(p["real"]["f"]); rf = [p["real"]["f"][o] for o in O]; dom = lambda a, b: all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
        p["real_dominated"] = any(dom([fr["f"][o] for o in O], rf) for fr in p["front"]); p["presets"] = {n: v for n, v in p["presets"].items() if n in keep}
        for fr in p["front"]: fr.pop("weights", None)
    sc[k] = dict(label=LAB[k], stakeholder_weights=r["stakeholder_weights"], pairs=r["pairs"], notes=r["notes"])

TILES = {"N32E077": "Lahaul, upper Kullu and east Chamba (N32E077)", "N31E078": "Kinnaur and east Shimla (N31E078)", "N32E078": "Spiti and upper Kinnaur (N32E078)"}
for k, lab in TILES.items():
    f = f"a7/results/twin_report_{k}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); keep = ("Shortest", "Hand-set", "Learned (A1)")
    for p in r["pairs"]:
        O = list(p["real"]["f"]); rf = [p["real"]["f"][o] for o in O]; dom = lambda a, b: all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
        p["real_dominated"] = any(dom([fr["f"][o] for o in O], rf) for fr in p["front"]); p["presets"] = {n: v for n, v in p["presets"].items() if n in keep}
        for fr in p["front"]: fr.pop("weights", None)
    sc["tile_" + k] = dict(label="Region: " + lab + ", typical day", stakeholder_weights=r["stakeholder_weights"], pairs=r["pairs"], notes=r["notes"])
os.makedirs("site", exist_ok=True); json.dump(dict(scenarios=sc, objectives=list(next(iter(sc.values()))["pairs"][0]["front"][0]["f"].keys())), open("site/twin_data.json", "w"), separators=(",", ":")); print("wrote site/twin_data.json", {k: len(v["pairs"]) for k, v in sc.items()}, round(os.path.getsize("site/twin_data.json") / 1e6, 2), "MB")
