"""Builds the deployable static site in dist/: index.html (small) + data/*.json + three.min.js + live_router.js + hp.js (Himachal tab).
Usage: python a4/a4_build_site.py   then serve dist/ with any static host (python3 -m http.server -d dist)."""
import json, os, shutil
os.makedirs("dist/data", exist_ok=True)
t = open("a4/console_template.html").read()
v3 = open("a4/view3d.js").read()
assert "/*__VIEW3D__*/" in t
open("dist/index.html", "w").write(t.replace("/*__VIEW3D__*/", v3))
a8 = {}
for k, fn in [("ci", "a8/results/ci.json"), ("sens", "a8/results/sensitivity.json"), ("cv", "a8/results/spatial_cv.json"), ("cmp", "a8/results/compare_summary.json")]:
    if os.path.exists(fn): a8[k] = json.load(open(fn))
if "sens" in a8: a8["sens"].pop("break_even", None); a8["sens"].pop("oat", None)
json.dump(a8, open("dist/data/a8.json", "w"), separators=(",", ":"))
for src, dst in [("site/console_data.json", "console.json"), ("site/twin_data.json", "twin.json"), ("site/live_data.json", "live.json"), ("site/dem3d.json", "dem3d.json"), ("site/hp_data.json", "hp.json")]:
    shutil.copy(src, "dist/data/" + dst)
shutil.copy("a4/vendor/three.min.js", "dist/three.min.js"); shutil.copy("a4/live_router.js", "dist/live_router.js"); shutil.copy("a4/hp.js", "dist/hp.js")
open("dist/404.html", "w").write("<meta http-equiv=refresh content='0;url=./'>")
print({f: os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk("dist") for f in fs})
