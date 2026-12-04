"""Himachal Pradesh protected areas, forest reserves and district boundaries from OpenStreetMap (Overpass).
  python fetch_osm_env.py
Outputs: data/raw/osm_protected_hp.json, data/raw/osm_districts_hp.json  (Overpass 'out geom' elements; rerun resumes, finished files are kept)."""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
out = Path("data/raw"); out.mkdir(parents=True, exist_ok=True)
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.openstreetmap.fr/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
AREA = 'area["ISO3166-2"="IN-HP"]["admin_level"="4"]->.hp;'
QUERIES = {
  "osm_protected_hp.json": f'[out:json][timeout:600];{AREA}(nwr(area.hp)["boundary"="protected_area"];nwr(area.hp)["leisure"="nature_reserve"];nwr(area.hp)["boundary"="national_park"];nwr(area.hp)["landuse"="forest"]["protect_class"];);out geom;',
  "osm_districts_hp.json": f'[out:json][timeout:600];{AREA}rel(area.hp)["boundary"="administrative"]["admin_level"="5"];out geom;',
}
def post(q, tries=8):
    last = None
    for a in range(tries):
        m = MIRRORS[a % len(MIRRORS)]
        try:
            req = urllib.request.Request(m, data=urllib.parse.urlencode({"data": q}).encode(), headers={"User-Agent": "capstone-road-research/1.0"})
            return json.load(urllib.request.urlopen(req, timeout=600))
        except Exception as ex:
            last = ex; wait = min(10 * (a + 1), 60); print(f"   {m.split('/')[2]}: {ex}; waiting {wait}s", flush=True); time.sleep(wait)
    raise RuntimeError(last)
if __name__ == "__main__":
    for name, q in QUERIES.items():
        dst = out / name
        if dst.exists() and dst.stat().st_size > 1000: print("have", dst); continue
        print("fetching", name, flush=True); d = post(q); tmp = Path(str(dst) + ".part"); json.dump(d, open(tmp, "w")); tmp.rename(dst)
        els = d.get("elements", []); print("  saved", dst, len(els), "elements;", sorted({e.get("tags", {}).get("name", "?") for e in els})[:12], flush=True)
