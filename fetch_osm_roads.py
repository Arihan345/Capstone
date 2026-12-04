"""A0: download every OpenStreetMap road inside the Copernicus tile (76 to 77 E, 32 to 33 N) from the public Overpass API.
The tile is cut into 16 chunks so each request is small; finished chunks are kept, so you can stop and rerun.
Output: data/raw/osm/chunk_*.json (raw)  and  data/raw/osm_roads_tile.json (merged list of roads).
Usage (needs internet):  python fetch_osm_roads.py       takes 5 to 20 minutes"""
import json, time, sys, urllib.request, urllib.parse
from pathlib import Path
W, S, E, N = 76.0, 32.0, 77.0, 33.0
STEP = 0.25
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
HW = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
KEEP = ("highway", "ref", "name", "surface", "smoothness", "bridge", "tunnel", "maxspeed", "lanes", "oneway")
out_dir = Path("data/raw/osm"); out_dir.mkdir(parents=True, exist_ok=True)

def fetch_split(s, w, n, e, depth=0):
    """Try the whole box; if the servers refuse, cut it into four and merge."""
    try: return fetch(s, w, n, e)
    except RuntimeError as ex:
        if depth >= 2: raise SystemExit(f"giving up: {ex}")
        print(f"   splitting box into 4 (level {depth+1})", flush=True)
        ms, mw = (s + n) / 2, (w + e) / 2; els = {}
        for a in [(s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)]:
            for el in fetch_split(*a, depth + 1).get("elements", []): els[el["id"]] = el
            time.sleep(3)
        return {"elements": list(els.values())}

def fetch(s, w, n, e):
    q = f'[out:json][timeout:240];way["highway"~"^({HW})$"]({s},{w},{n},{e});out geom tags;'
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(3):
        url = MIRRORS[attempt % len(MIRRORS)]
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "capstone-road-research/1.0"})
            return json.load(urllib.request.urlopen(req, timeout=300))
        except Exception as ex:
            last = ex; print(f"   attempt {attempt+1} on {url.split('/')[2]} failed: {ex}"); time.sleep(5 + 5 * attempt)
    raise RuntimeError(last)

chunks = []
lat = S
while lat < N - 1e-9:
    lon = W
    while lon < E - 1e-9:
        chunks.append((round(lat, 4), round(lon, 4), round(lat + STEP, 4), round(lon + STEP, 4))); lon += STEP
    lat += STEP
for i, (s, w, n, e) in enumerate(chunks):
    f = out_dir / f"chunk_{i:02d}.json"
    if f.exists(): print(f"chunk {i+1}/{len(chunks)} already downloaded"); continue
    print(f"chunk {i+1}/{len(chunks)}  lat {s}-{n}  lon {w}-{e}", flush=True)
    f.write_text(json.dumps(fetch_split(s, w, n, e))); time.sleep(5)
roads = {}
for f in sorted(out_dir.glob("chunk_*.json")):
    for el in json.loads(f.read_text()).get("elements", []):
        if el.get("type") != "way" or "geometry" not in el or len(el["geometry"]) < 2: continue
        roads[el["id"]] = {"id": el["id"], "tags": {k: v for k, v in el.get("tags", {}).items() if k in KEEP},
                           "coords": [[round(p["lon"], 6), round(p["lat"], 6)] for p in el["geometry"]]}
Path("data/raw/osm_roads_tile.json").write_text(json.dumps(list(roads.values())))
from collections import Counter
print(f"saved {len(roads)} road segments to data/raw/osm_roads_tile.json")
print(Counter(r["tags"].get("highway") for r in roads.values()).most_common())
