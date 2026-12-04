"""A0: rebuild everything from raw files with one command.
Usage:  python rebuild.py            checks raw data, writes the manifest, builds the layer caches, runs the A1 evaluation
        python rebuild.py --fetch    also runs any fetch script whose output is missing (needs internet)
        python rebuild.py --quick    skip the A1 evaluation
Each step is skipped with a message if its inputs are missing, so the rebuild never fails silently."""
import subprocess, sys, time
from pathlib import Path
FETCH = {"data/raw/osm_roads_tile.json": "fetch_osm_roads.py", "data/raw/worldcover_tile.tif": "fetch_worldcover.py", "data/raw/rain_era5_cells.json": "fetch_rain_events.py", "data/raw/ref_roads.json": "fetch_roads.py", "data/raw/osm_context.json": "fetch_osm_context.py", "data/raw/soilgrids_tile.npz": "fetch_soil.py"}
STEPS = [("data manifest", "a0_manifest.py", []), ("unit tests for A2 and A3", "tests/test_a2_a3.py", []),
         ("study-area hazard model", "train_hazard.py", ["data/raw/hp_landslides.csv"]),
         ("whole-tile layers and per-fold hazard layers", "a1/a1_tile_prep.py", ["data/raw/osm_roads_tile.json"]),
         ("A1 evaluation (5 seeds)", "a1/a1_eval.py", ["data/raw/osm_roads_tile.json", "models/tile_lsm_folds.npz"]),
         ("A3 rainfall-coupled hazard", "a3/a3_rain.py", ["data/raw/rain_era5_cells.json"]),
         ("A2 lifecycle evaluation", "a2/a2_eval.py", ["data/raw/osm_roads_tile.json", "models/tile_lsm_folds.npz"]),
         ("A2 validation along real roads", "a2/a2_validate.py", ["data/raw/osm_roads_tile.json", "models/tile_lsm_folds.npz"])]
def run(script):
    """Always run from the repo root so `src/` and `models/` resolve; a1/ scripts import each other from their own folder."""
    t = time.time(); r = subprocess.run([sys.executable, script]); return r.returncode, time.time() - t
if __name__ == "__main__":
    if "--fetch" in sys.argv:
        for out, s in FETCH.items():
            if not Path(out).exists(): print("fetching", out); subprocess.run([sys.executable, s])
    missing = [o for o in FETCH if not Path(o).exists()]
    if missing: print("MISSING raw data (run with --fetch or the fetch scripts):", missing)
    for name, script, needs in STEPS:
        if "--quick" in sys.argv and "evaluation" in name: continue
        if any(not Path(n).exists() for n in needs): print(f"SKIP {name}: inputs missing"); continue
        print(f"== {name}", flush=True); code, secs = run(script)
        print(f"   {'ok' if code == 0 else 'FAILED (' + str(code) + ')'} in {secs:.0f}s")
