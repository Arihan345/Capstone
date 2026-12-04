"""A0 Tier 2: OSM exposure data for A2: buildings (centres) in the study area, and tile-wide places, bridges, hospitals and schools.
Output: data/raw/osm_context.json  {buildings:[[lon,lat]...], places:[{name,place,lon,lat}], bridges:[[lon,lat]...], facilities:[{kind,lon,lat}]}
Usage: python fetch_osm_context.py     (needs internet; 2 to 10 minutes)"""
import json, time, urllib.request, urllib.parse
from pathlib import Path
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
def q(body, timeout=300):
    data = urllib.parse.urlencode({"data": f"[out:json][timeout:240];{body}"}).encode()
    for att in range(6):
        url = MIRRORS[att % len(MIRRORS)]
        try: return json.load(urllib.request.urlopen(urllib.request.Request(url, data=data, headers={"User-Agent": "capstone-road-research/1.0"}), timeout=timeout))["elements"]
        except Exception as ex: print(f"   attempt {att+1} on {url.split('/')[2]}: {ex}", flush=True); time.sleep(10 * (att + 1))
    raise SystemExit("giving up; rerun in a few minutes")
CACHE = Path("data/raw/osm_context_parts.json"); C = json.loads(CACHE.read_text()) if CACHE.exists() else {}
def save(): CACHE.write_text(json.dumps(C))
def boxes(n=3):   # tile cut into n x n sub-boxes, so that no single query is heavy
    d = 1.0 / n
    return [(round(32 + i * d, 4), round(76 + j * d, 4), round(32 + (i + 1) * d, 4), round(76 + (j + 1) * d, 4)) for i in range(n) for j in range(n)]
def staged(key, bxs, make, parse):
    C.setdefault(key, {})
    for bx in bxs:
        bk = ",".join(map(str, bx))
        if bk in C[key]: continue
        C[key][bk] = parse(q(make(bx))); save(); print(f"   {key} {bk}: {len(C[key][bk])}", flush=True); time.sleep(3)
    return [x for v in C[key].values() for x in v]
bs = [(s0, w0, round(s0 + 0.15, 4), round(w0 + 0.15, 4)) for s0 in (32.05, 32.20) for w0 in (76.15, 76.30)]
print("buildings in the study area (4 sub-boxes)", flush=True)
b = staged("buildings", bs, lambda x: f'way["building"]({x[0]},{x[1]},{x[2]},{x[3]});out center;', lambda els: [[round(e["center"]["lon"], 5), round(e["center"]["lat"], 5)] for e in els if "center" in e])
b = [list(t) for t in {tuple(p) for p in b}]; print(len(b), "buildings", flush=True)
tb = boxes(2)
places = staged("places", tb, lambda x: f'node["place"~"city|town|village|hamlet"]({x[0]},{x[1]},{x[2]},{x[3]});out;', lambda els: [{"name": e.get("tags", {}).get("name"), "place": e["tags"].get("place"), "lon": e["lon"], "lat": e["lat"]} for e in els])
print(len(places), "places", flush=True)
br = staged("bridges", boxes(3), lambda x: f'way["bridge"]["highway"]({x[0]},{x[1]},{x[2]},{x[3]});out center;', lambda els: [[round(e["center"]["lon"], 5), round(e["center"]["lat"], 5)] for e in els if "center" in e])
print(len(br), "road bridges", flush=True)
fac = staged("facilities", boxes(3), lambda x: f'(node["amenity"~"hospital|clinic|school|college"]({x[0]},{x[1]},{x[2]},{x[3]});way["amenity"~"hospital|clinic|school|college"]({x[0]},{x[1]},{x[2]},{x[3]}););out center;', lambda els: [{"kind": e["tags"].get("amenity"), "lon": e.get("lon", e.get("center", {}).get("lon")), "lat": e.get("lat", e.get("center", {}).get("lat"))} for e in els])
print(len(fac), "hospitals, clinics and schools", flush=True)
Path("data/raw/osm_context.json").write_text(json.dumps({"buildings": b, "places": places, "bridges": br, "facilities": fac})); print("saved data/raw/osm_context.json")
