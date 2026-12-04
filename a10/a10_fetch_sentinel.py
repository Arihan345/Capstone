"""A10: download Sentinel-2 L2A bands for the Dharamshala box, before and after the monsoon, for landslide-scar mapping.
Source: AWS Earth Search STAC (https://earth-search.aws.element84.com/v1, collection sentinel-2-l2a). No account or key. Cloud-optimised files, so only the box is read (about 100-300 MB per scene, not the whole tile).
For each year and each window (pre: 1 Apr-31 May, post: 1 Oct-30 Nov) it takes the least-cloudy scene that covers the whole box and writes data/sentinel/s2_<year>_<pre|post>_<band>.tif (uint16, UTM) plus a small JSON with the scene id and date.
Bands: blue (B02), green (B03), red (B04), nir (B08), swir16 (B11), swir22 (B12), scl (scene classification, for the cloud mask).
Usage (from the project folder):  python3 a10/a10_fetch_sentinel.py [--years 2024 2025] [--windows post] [--bands blue red nir swir16 swir22 scl] [--target 11-17] [--box 31.9 32.5 76.1 76.6] [--out data/sentinel] [--selftest]
Skips files that exist, so re-running resumes. Needs numpy, rasterio and pyproj (already used by the project)."""
import sys, os, json, time, argparse, urllib.request
import numpy as np
API = "https://earth-search.aws.element84.com/v1/search"
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22", "scl"]   # --bands overrides (scar mapping needs no green)
WINDOWS = {"pre": ("04-01", "05-31"), "post": ("10-01", "11-30")}

def search(box, d0, d1, max_cloud=40, limit=60, retries=4):
    body = dict(collections=["sentinel-2-l2a"], bbox=[box[2], box[0], box[3], box[1]], datetime=f"{d0}T00:00:00Z/{d1}T23:59:59Z", limit=limit, query={"eo:cloud_cover": {"lt": max_cloud}}, sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}])
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)["features"]
        except Exception as e:
            print("  search retry", k + 1, e, flush=True); time.sleep(5 * (k + 1))
    return []

def covers(item, box):
    b = item["bbox"]; return b[0] <= box[2] and b[2] >= box[3] and b[1] <= box[0] and b[3] >= box[1]

def pick(items, box, target=None, year=None, max_cloud=15):
    """Least cloudy scene covering the box. With target (month-day) the scene closest in date to it among scenes under max_cloud percent: same sun angle across years."""
    ok = [i for i in items if covers(i, box) and all(b in i["assets"] for b in BANDS)]
    if target and year:
        import datetime as dt
        t = dt.date(year, int(target[:2]), int(target[3:])); off = lambda i: abs((dt.date.fromisoformat(i["properties"]["datetime"][:10]) - t).days)
        good = [i for i in ok if i["properties"].get("eo:cloud_cover", 100) < max_cloud]
        return sorted(good, key=off)[:3]
    return sorted(ok, key=lambda i: i["properties"].get("eo:cloud_cover", 100))[:3]

def clip_write(href, box, dst, retries=4):
    import rasterio
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    for k in range(retries):
        try:
            with rasterio.open(href) as s:
                t = Transformer.from_crs("EPSG:4326", s.crs, always_xy=True); xs, ys = zip(*[t.transform(lo, la) for lo in (box[2], box[3]) for la in (box[0], box[1])])
                w = from_bounds(min(xs), min(ys), max(xs), max(ys), s.transform).round_offsets().round_lengths(); a = s.read(1, window=w, boundless=False)
                prof = s.profile; prof.update(height=a.shape[0], width=a.shape[1], transform=s.window_transform(w), compress="deflate", tiled=False, count=1); prof.pop("blockxsize", None); prof.pop("blockysize", None)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with rasterio.open(dst + ".part", "w", **prof) as o: o.write(a, 1)
            os.replace(dst + ".part", dst); return a.shape
        except Exception as e:
            print("    read retry", k + 1, str(e)[:100], flush=True); time.sleep(5 * (k + 1))
    return None

def selftest():
    box = (31.9, 32.5, 76.1, 76.6)
    good = dict(bbox=[75.9, 31.5, 77.2, 32.9], assets={b: {} for b in BANDS}, properties={"eo:cloud_cover": 5.0}, id="g")
    part = dict(bbox=[76.3, 31.5, 77.2, 32.9], assets={b: {} for b in BANDS}, properties={"eo:cloud_cover": 1.0}, id="p")
    miss = dict(bbox=[75.9, 31.5, 77.2, 32.9], assets={"red": {}}, properties={"eo:cloud_cover": 0.0}, id="m")
    r = pick([part, miss, good], box); assert [i["id"] for i in r] == ["g"], r
    print("selftest ok: partial-coverage and missing-band scenes are skipped"); sys.exit(0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025]); ap.add_argument("--box", nargs=4, type=float, default=[31.9, 32.5, 76.1, 76.6])
    ap.add_argument("--out", default="data/sentinel"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--windows", nargs="+", default=["pre", "post"]); ap.add_argument("--bands", nargs="+", default=None); ap.add_argument("--target", default=None, help="month-day, e.g. 11-17: pick the scene closest to this date"); a = ap.parse_args()
    if a.bands: BANDS[:] = a.bands
    if a.selftest: selftest()
    box = tuple(a.box); done = []
    for y in a.years:
        for w, (m0, m1) in [(k, v) for k, v in WINDOWS.items() if k in a.windows]:
            tag = f"s2_{y}_{w}"; meta = os.path.join(a.out, tag + ".json")
            if os.path.exists(meta) and all(os.path.exists(os.path.join(a.out, f"{tag}_{b}.tif")) for b in BANDS): print(tag, "already complete"); continue
            print(f"{tag}: searching {y}-{m0} to {y}-{m1}", flush=True); items = pick(search(box, f"{y}-{m0}", f"{y}-{m1}", max_cloud=40 if not a.target else 15), box, a.target if w == "post" else None, y)
            if not items: print("  no scene covers the box with under 40 percent cloud; try --years with another year"); continue
            for it in items:
                print(f"  trying {it['id']} cloud {it['properties'].get('eo:cloud_cover'):.1f}% date {it['properties']['datetime'][:10]}", flush=True); ok = True
                for b in BANDS:
                    dst = os.path.join(a.out, f"{tag}_{b}.tif")
                    if os.path.exists(dst): continue
                    sh = clip_write(it["assets"][b]["href"], box, dst); print("   ", b, sh, flush=True); ok &= sh is not None
                if ok: json.dump(dict(id=it["id"], date=it["properties"]["datetime"], cloud=it["properties"].get("eo:cloud_cover"), box=box), open(meta, "w")); done.append(tag); break
    print("done:", done, "files in", a.out)
