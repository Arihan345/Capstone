"""Fetch real reference roads (OSRM public demo server) between town pairs inside the study area.
Output: data/raw/ref_roads.json  {name: {"od": [[lon,lat],[lon,lat]], "coords": [[lon,lat],...], "dist_km": x}}
Usage: python fetch_roads.py   (needs internet; ~20 s)"""
import json, time, urllib.request
from pathlib import Path

PLACES = {  # approximate (lon, lat); OSRM snaps each point to the nearest road
    "Kangra": (76.2619, 32.0998), "Gaggal": (76.2634, 32.1651), "Dharamshala": (76.3234, 32.2190),
    "McLeodGanj": (76.3213, 32.2426), "Sidhbari": (76.3290, 32.1960), "NagrotaBagwan": (76.3900, 32.1138),
    "Dharamkot": (76.3250, 32.2580),
}
PAIRS = [("Kangra", "McLeodGanj"), ("Kangra", "Dharamshala"), ("Gaggal", "Dharamshala"), ("Gaggal", "McLeodGanj"),
         ("NagrotaBagwan", "Dharamshala"), ("NagrotaBagwan", "Kangra"), ("Sidhbari", "Kangra"),
         ("Dharamshala", "Dharamkot"), ("NagrotaBagwan", "McLeodGanj"), ("Gaggal", "NagrotaBagwan")]
out = {}
for a, b in PAIRS:
    (x1, y1), (x2, y2) = PLACES[a], PLACES[b]
    url = f"https://router.project-osrm.org/route/v1/driving/{x1},{y1};{x2},{y2}?overview=full&geometries=geojson"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "capstone-road-research/1.0"})
            d = json.load(urllib.request.urlopen(req, timeout=60))
            r = d["routes"][0]
            out[f"{a}-{b}"] = {"od": [[x1, y1], [x2, y2]], "coords": r["geometry"]["coordinates"], "dist_km": r["distance"] / 1000}
            print(f"{a}-{b}: {r['distance']/1000:.1f} km, {len(r['geometry']['coordinates'])} pts"); break
        except Exception as e:
            print(f"{a}-{b}: attempt {attempt+1} failed: {e}"); time.sleep(3)
    time.sleep(1.5)
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/raw/ref_roads.json").write_text(json.dumps(out))
print(f"saved {len(out)} roads to data/raw/ref_roads.json")
