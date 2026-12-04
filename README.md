# AI-Enabled Digital Twin Framework for Climate-resilient Mountain Road Alignment using GIS

B.E. Final Year Capstone, Thapar Institute of Engineering and Technology (CPG 2026-231, December 2026).
Study area: Dharamshala, Himachal Pradesh, extended to seven 1-degree Copernicus tiles covering Himachal.

**Team:** N Ramya (102303009), Isha Gupta (102303007), Mohammad Aaban (102303015), Yashika Sharma (102317089), Arihan Andotra (102303750)
**Mentors:** Dr. Tarunpreet Bhatia (CSED), Dr. Tanuj Chopra (CED)

## What it does

Plans a road that does not exist yet from point A to point B, and judges it on cost, landslide risk, flood exposure, closure resilience, environment and people served.

| Stage | Folder | What it produces |
|---|---|---|
| A0 Data and admission | `a0_*.py`, `a0_out/`, `data/` | Source manifest, and a test that decides which extra layers may enter the hazard model |
| A1 Learned routing | `a1/` | Road-preference model learned from real roads (resource selection), and a gradient-aware router |
| A2 Lifecycle cost | `a2/` | Build, maintenance, repair, closure and user cost on Himachal PWD / PMGSY rates |
| A3 Rainfall coupling | `a3/` | Case-crossover test of how rainfall shifts landslide risk |
| A5 Transfer to other tiles | `a5/` | Does the hazard model, rainfall model and routing carry over to tiles it never saw |
| A6/A7 Integrated planner | `a6/`, `a7/` | Multi-objective search (NSGA-II) and stakeholder weighting (AHP) |
| A8 Robustness | `a8/` | Cost-rate sensitivity, spatial cross-validation, hairpin and cost checks |
| A9, A10 Extensions | `a9/`, `a10/` | Damage and district checks, hazard on all tiles, scar mapping, factor catalogue |
| A4 Road Twin Console | `a4/`, `site/` | Interactive 2D map, 3D terrain, and plan-any-two-points routing in the browser |

Method notes for each stage are in `docs/` (for example `docs/A5.md`, `docs/A8.md`).

## Road Twin Console (the web app)

A static site: no server code. Build and preview:

```bash
python3 a4/a4_build_site.py                  # writes dist/
python3 -m http.server 8000 -d dist          # open http://localhost:8000
```

Do not open `dist/index.html` by double-click: the browser blocks the data files when a page is opened from disk.

Deploy `dist/` to any static host (Netlify Drop, GitHub Pages, Vercel); see `docs/DEPLOY.md`.
A pre-built copy is in `site/road_twin_console_site.zip`.

Inputs the build reads: `site/console_data.json`, `site/twin_data.json`, `site/live_data.json`, `site/dem3d.json`, `a4/vendor/three.min.js`, `a4/live_router.js`, and `a8/results/*.json`.

Console sources: `a4/console_template.html` (interface), `a4/view3d.js` (3D view, including pick A and B on the terrain), `a4/live_router.js` (in-browser router).
The older single-file build is kept as `a4/console_template_v1_single_file.html` and no longer builds.

## Running the analysis

Python 3.10+. Create an environment and install:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Raw data goes in `data/raw/` and is not committed (it is several GB). Fetch helpers: `fetch_*.py`, `a5/a5_fetch.py`, `a10/a10_fetch_sentinel.py`. The original single-region pipeline runs with `python run_pipeline.py`.

Memory: the 14-feature terrain stack for one 1-degree tile needs about 3 GB of RAM. On a machine with 4 GB, run tiles one at a time (see `a5/a5_hazard_newtiles_run.py`).

## Data sources

Copernicus GLO-30 DEM, OpenStreetMap roads and buildings, ESA WorldCover 2021, SoilGrids, ERA5 rainfall, NASA Global Landslide Catalog, HMA Landslide Catalog v2, a Himachal Pradesh landslide inventory, GEM active faults, GLiM lithology. Each is logged in `data/manifest.json` and `docs/DATA_MANIFEST.md` with its licence.

## Limits

- Hazard is a relative ranking, not a probability.
- Costs use PMGSY 2025 rates and a few assumed unit rates; read cost figures as relative units, not budgets.
- Traffic is a population proxy, not a count. The flood layer is a terrain screening index, not a flood model.
- Stakeholder weights are placeholders: no domain experts were available to set them.
- District-level damage checks are inconclusive.
- Landslide records are sparse in Lahaul and Spiti, so hazard transfer there is weakly tested.

## Citation and licence

Academic project; no licence is granted for reuse until the team adds one. Data layers keep their own licences (see the manifest).
