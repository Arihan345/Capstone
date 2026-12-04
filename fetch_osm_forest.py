"""Reserved and protected forest in the Dharamshala study window from OpenStreetMap (Overpass), for the legal forest-clearance flag.
  python fetch_osm_forest.py
Output: data/raw/osm_forest_study.json (skipped if it already exists and is larger than 1 KB). Run on your own machine; the cloud sandbox cannot reach Overpass.
OSM tags forest administration unevenly in Himachal, so treat the result as a partial layer; the Forest Department's own boundaries are the authority."""
import json, urllib.parse, urllib.request, time
from pathlib import Path
from fetch_osm_env import MIRRORS, post
BBOX = "31.95,76.05,32.45,76.55"      # S,W,N,E, a margin around the study area (76.15-76.45 E, 32.05-32.35 N)
Q = f'[out:json][timeout:600];(nwr({BBOX})["boundary"="forest_reserve"];nwr({BBOX})["landuse"="forest"]["name"~"[Rr]eserve|[Pp]rotected|RF|PF"];nwr({BBOX})["boundary"="forest"];);out geom;'
if __name__ == "__main__":
    dst = Path("data/raw/osm_forest_study.json")
    if dst.exists() and dst.stat().st_size > 1000: print("have", dst)
    else:
        d = post(Q); json.dump(d, open(dst, "w")); els = d.get("elements", []); print("saved", dst, len(els), "elements", sorted({e.get("tags", {}).get("name", "?") for e in els})[:12])
        if not els:      # diagnostic: what forest-like objects does OSM hold here at all?
            dq = f'[out:json][timeout:300];(nwr({BBOX})["landuse"="forest"];nwr({BBOX})["natural"="wood"];nwr({BBOX})["boundary"];);out tags;'
            t = post(dq).get("elements", []); from collections import Counter
            print("OSM objects in the window:", len(t)); print(Counter((e["tags"].get("landuse") or e["tags"].get("natural") or "boundary=" + e["tags"].get("boundary", "?")) for e in t).most_common(8)); print("names:", sorted({e["tags"].get("name") for e in t if e["tags"].get("name")})[:25])
