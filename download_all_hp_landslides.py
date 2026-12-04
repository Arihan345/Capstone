import io
import json
import time
import urllib3
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Construct URL cleanly so clipboard/terminal never alters it
HOST = "bhuvan-vec2" + ".nrsc.gov.in"
WMS_URL = f"https://{HOST}/bhuvan/wms"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": f"https://nrsc.gov.in"
}

session = requests.Session()
retries = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
session.mount("https://", HTTPAdapter(max_retries=retries))

# Himachal Pradesh bounding box
MIN_LON, MIN_LAT, MAX_LON, MAX_LAT = 75.5, 30.3, 79.0, 33.3
GRID_STEPS = 8    # 8x8 grid of 1024x1024 tiles (~40m resolution)
TILE_SIZE = 1024

def download_layer(layer_name, output_file):
    lons = np.linspace(MIN_LON, MAX_LON, GRID_STEPS + 1)
    lats = np.linspace(MIN_LAT, MAX_LAT, GRID_STEPS + 1)
    raw_polys = []

    print(f"\n--- Downloading {layer_name} -> {output_file} ---")
    total = GRID_STEPS * GRID_STEPS
    done = 0
    for i in range(GRID_STEPS):
        for j in range(GRID_STEPS):
            done += 1
            bbox = (lons[i], lats[j], lons[i+1], lats[j+1])
            params = {
                "SERVICE": "WMS",
                "VERSION": "1.1.1",
                "REQUEST": "GetMap",
                "LAYERS": layer_name,
                "STYLES": "",
                "SRS": "EPSG:4326",
                "BBOX": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
                "WIDTH": TILE_SIZE,
                "HEIGHT": TILE_SIZE,
                "FORMAT": "image/png",
                "TRANSPARENT": "TRUE"
            }
            print(f"  Tile {done}/{total} ({i+1},{j+1})...", end="\r")
            for attempt in range(4):
                try:
                    r = session.get(WMS_URL, params=params, headers=HEADERS, timeout=60)
                    break
                except Exception:
                    time.sleep(2 * (attempt + 1))
            else:
                print(f"\n  [!] Skipped tile ({i+1},{j+1}) after retries")
                continue

            if r.status_code != 200 or "image" not in r.headers.get("Content-Type", ""):
                continue

            img = Image.open(io.BytesIO(r.content)).convert("RGBA")
            arr = np.array(img)
            mask = (arr[:, :, 3] > 128).astype(np.uint8)
            if mask.sum() == 0:
                continue

            transform = from_bounds(*bbox, TILE_SIZE, TILE_SIZE)
            for geom, val in shapes(mask, mask=(mask == 1), transform=transform):
                poly = shape(geom)
                if poly.area > 0:
                    raw_polys.append(poly)
            time.sleep(0.15)

    if not raw_polys:
        print(f"  [!] No polygons returned for {layer_name}          ")
        return

    print("  Merging tile boundaries...                    ")
    merged = unary_union(raw_polys)
    final_polys = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]

    features = [
        {
            "type": "Feature",
            "properties": {"id": idx + 1, "layer": layer_name},
            "geometry": mapping(p)
        }
        for idx, p in enumerate(final_polys)
    ]

    with open(output_file, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    print(f"  Saved {len(features)} polygons to {output_file}")

if __name__ == "__main__":
    print(f"Target server: {WMS_URL}")
    layers = [
        "disaster:LS_HIMACHALPRADESH_2023",
        "disaster:ls_HP_2014_SLIM",
        "disaster:HP_SLIM_2014_GCS"
    ]
    for name in layers:
        safe_name = name.replace(":", "_") + ".geojson"
        download_layer(name, safe_name)

    print("\nAll downloads complete!")
