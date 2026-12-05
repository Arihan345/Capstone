# Extension from four tiles to (almost) all of Himachal Pradesh, 2026-12-04

## What was added
Three Copernicus 30 m tiles, ESA WorldCover and OSM roads: N32E077 (Lahaul, upper Kullu, east Chamba), N31E078 (Kinnaur, east Shimla), N32E078 (Spiti, upper Kinnaur). With the four earlier tiles the DEM now covers 94.6% of HP by area (computed from the OSM district boundaries). Not downloaded: N32E075 (3.3%), N33E076 (2.1%), N30E076 (0.6%), N31E075 (0.3%). Fetch script: `fetch_hp_full.py` (core tiles complete, no failed steps).
OSM road density in the new tiles is low: 1,109 km (N32E077), 1,379 km (N31E078), 1,301 km (N32E078), against 9,505 km in N31E077 and 17,873 km in N30E077. Roads there are sparsely mapped, so real-road validation is thinner.
Sites inside the new tiles (after one point per 30 m cell): N32E077 inventory 216, GSI 1,160, Bhuvan 2023 309; N31E078 138 / 1,666 / 155; N32E078 18 / 626 / 100.

## Hazard transfer (a10/a10_hazard_newtiles.py; 5 seeds, 300 trees, negatives within 10 km of a site and at least 200 m from one)
Models trained on the home tile only (N32E076) and scored on each new tile's sites. M0 = inventory only; M2 = inventory + GSI + Bhuvan 2023. 14 features. Edge-fill cells (0 m corners of the rotated UTM grid) and a 17-cell rim are excluded from the negative pool. A first run without that mask is kept as `hazard_newtiles_summary_nofillmask.csv`; masking changed some cells by up to 0.25 AUC, so the masked table is the one to quote.
| Target | Test sites | M0 inventory | M2 union | In-tile ceiling (union, 3 km block CV) |
|---|---|---|---|---|
| N32E077 | GSI | 0.561 | 0.782 | 0.858 |
| N32E077 | Inventory | 0.887 | 0.889 | 0.881 |
| N32E077 | Bhuvan 2023 | 0.736 | 0.753 | 0.737 |
| N31E078 | GSI | 0.586 | 0.822 | 0.884 |
| N31E078 | Inventory | 0.930 | 0.950 | 0.882 |
| N31E078 | Bhuvan 2023 | 0.574 | 0.503 | 0.557 |
| N32E078 | GSI | 0.577 | 0.887 | 0.923 |
| N32E078 | Inventory (n = 18) | 0.915 | 0.969 | 0.950 |
| N32E078 | Bhuvan 2023 | 0.588 | 0.537 | 0.668 |
- The union model transfers well to GSI sites in all three tiles (0.78-0.89 against 0.56-0.59 for the inventory model), and close to its in-tile ceiling in Spiti.
- Inventory sites: both models score 0.89-0.97; the union is equal or better. N32E078 has only 18 inventory sites, so that cell is not reliable.
- Bhuvan 2023 polygons are the weak spot: the union gives no gain, and 0.50-0.54 in Kinnaur and Spiti. Even a model trained inside the tile only reaches 0.56 in Kinnaur. The WMS-derived, merged polygons are not a reliable target at high altitude; the Bhuvan layer should not be used to claim hazard validation there.
- Without elevation (13 features), transfer on GSI falls to 0.71-0.73 (union) and about 0.50-0.55 (inventory). Elevation does most of the cross-region work, and the elevation bands in Spiti (3,000-6,500 m) are outside what the home tile contains. Read the Spiti numbers as optimistic about generalisation to terrain with no training data: GSI sites there are imagery-interpreted and are partly glacial and periglacial features that terrain alone can separate.
- Re-check of the home-tile union test with the same fill mask (`a10_hazard_union_masked.py`): M0 inventory AUC 0.887 (was 0.880); M2 gain on GSI +0.107 (was +0.105); M2 loss on inventory 0.032 (was 0.034); M2 gain on Bhuvan +0.008 (was +0.012). Conclusions unchanged.

## Route transfer (a5/a5_route_transfer.py with A5_TILES and A5_TAG; 3 seeds, up to 15 trips per quadrant; corridor F1 at 150 m, trips are real road stretches of 6-20 km)
Learned model trained on home-tile roads only, no target data used.
| Tile | Shortest | Hand-set | Learned, transferred | Learned, in-tile (ceiling) | Transferred minus hand-set (95% CI) |
|---|---|---|---|---|---|
| N32E077 | 0.219 | 0.267 | 0.383 | 0.321 | +0.115 (0.086, 0.146) |
| N31E078 | 0.192 | 0.560 | 0.557 | 0.539 | -0.003 (-0.021, 0.015) |
| N32E078 | 0.193 | 0.432 | 0.461 | 0.458 | +0.029 (0.002, 0.057) |
The learned preferences beat shortest-path by 0.16 to 0.37 F1 on all three tiles, and match or beat hand-set weights. The earlier four tiles gave 0.34-0.41 for the transferred model. Trip counts per tile: 163, 156 and 147. Sparse OSM roads mean fewer independent trips than in the home tiles; the confidence intervals bootstrap over trips.

## Altitude surcharge (a8/a8_altitude.py)
The PMGSY SOR adds 7% to 186% to manpower and 3% to 30% to machine rates above 2,100 m. Share of mapped road above 2,100 m: N32E076 11%, N31E077 23%, N32E077 63%, N31E078 80%, N32E078 100% (median elevation 4,376 m). With 30% labour and 30% machinery assumed in a through rate (ASSUMPTION), the implied mean cost uplift on existing roads is 0.8% (home tile), 14% (N32E077), 13% (N31E078) and 41% (N32E078). The route cost model has not been re-run on the new tiles: a8 routes and costs are still home-tile results. For routes above 2,100 m the surcharge is an add-on to those costs, and it is the largest single uncertainty for Lahaul and Spiti.

## Union hazard model on all seven tiles, leave-one-tile-out (a10/a10_hazard_alltiles.py; 2 seeds, 150 trees)
For each tile, M0 (inventory only) and M2 (inventory + GSI + Bhuvan 2023) were trained on the other six tiles and scored on the held-out tile. AUC, M0 / M2:
| held-out tile | INV | GSI probable sites | Bhuvan 2023 |
|---|---|---|---|
| N32E076 (home) | 0.848 / 0.710 | 0.785 / 0.801 | 0.821 / 0.746 |
| N31E076 | 0.837 / 0.815 | 0.856 / 0.857 | 0.811 / 0.818 |
| N31E077 | 0.751 / 0.704 | 0.689 / 0.739 | 0.768 / 0.746 |
| N30E077 | 0.784 / 0.802 | 0.787 / 0.814 | 0.672 / 0.721 |
| N32E077 | 0.915 / 0.833 | 0.604 / 0.830 | 0.771 / 0.731 |
| N31E078 | 0.950 / 0.918 | 0.638 / 0.858 | 0.565 / 0.529 |
| N32E078 | 0.983 / 0.975 | 0.707 / 0.907 | 0.518 / 0.521 |
Reading: with six tiles of training, every tile except the Bhuvan layer in Kinnaur and Spiti is predicted well above chance (0.70-0.98). Adding GSI sites helps exactly where inventory is thin or unlike the training data (GSI AUC in N32E077 0.60 to 0.83, N31E078 0.64 to 0.86, N32E078 0.71 to 0.91). It can cost a little on the inventory itself (home tile 0.85 to 0.71). The inventory has only 18 points in N32E078 and 138 in N31E078, so those inventory AUCs are noisy. Bhuvan 2023 polygons stay near chance at altitude (0.52-0.57): this is a limit of the label layer or of the terrain features there, not something more training fixed. Rasters from the model that never saw each new tile: `models/lsm_union_loto_<tile>.npz` (mean hazard 0.23 / 0.33 / 0.23).

## Route versus real road, cost and lifecycle, new tiles (a5/a5_route_transfer.py with A5_COST=1; 3 seeds, 14 trips per quadrant, 147-163 trips per tile and method)
Cost: `a8_cost.cost2` with the 2025 base items (Rs 310.33/m3, pavement Rs 5.233 M/km, wall Rs 19,994/Rm, pipe culvert Rs 86,640). Hazard: the home-tile RF (the one used for routing). Altitude uplift uses the PMGSY bands with ASSUMED 30% labour and 30% machinery shares. Median ratio of the method's route to the real road on the same trip:
| tile | method | corridor F1 | cost ratio | length ratio | hazard ratio |
|---|---|---|---|---|---|
| N31E078 | Learned, transferred | 0.56 | 0.48 | 0.88 | 1.17 |
| N31E078 | Shortest | 0.19 | 0.63 | 0.70 | 0.76 |
| N32E077 | Learned, transferred | 0.38 | 0.66 | 0.92 | 1.12 |
| N32E077 | Shortest | 0.22 | 0.89 | 0.77 | 0.84 |
| N32E078 | Learned, transferred | 0.46 | 0.73 | 0.92 | 1.12 |
| N32E078 | Shortest | 0.19 | 0.82 | 0.77 | 0.77 |
Real roads cost Rs 15.9 / 7.9 / 7.1 M per km (median, N31E078 / N32E077 / N32E078); mean altitude uplift 13% / 25% / 37%. The altitude uplift is almost the same for routes and real roads (ratio with and without uplift within 0.04), so it changes the absolute cost, not the ranking.
Lifecycle (A2 base rates, 30 years, 8%): learned-transferred routes cost 0.34 / 0.47 / 0.63 of the real road, and beat it on 98% / 90% / 84% of trips. The Shortest route is 1.4-2.0 times dearer than the real road (it is cheaper in length but cuts across steep ground); it wins only 22-28% of trips. Repair plus closure is 5-9% of lifecycle cost for learned routes and 1-2% for Shortest.
Caveats: (1) the lifecycle build term uses the earthwork-index model calibrated on the home tile, and it gives much lower ratios (0.2-0.6) than the section-based cost (0.5-0.7) in steep terrain, so read it as the direction of the result, not the size; (2) learned routes are 3-17% more hazardous than the real roads on the home-tile hazard map, i.e. the router copies where roads go, and does not avoid hazard better than existing engineers did; the saving comes from cost, not safety; (3) real roads include hairpins and legacy alignments with unknown standard, so a ratio below 1 is not proof of a better design.

## Integrated planning twin on the new tiles (a7/twin_tile.py, a7/twin_tile_analyse.py; added 2026-12-05)
Six-objective twin (cost, landslide risk, flood exposure, closure resilience, environment, people served), NSGA-II (population 32, 12 generations) and the five placeholder stakeholder picks, run in a road-dense 0.3 degree window of each new tile (N32E077 window at 77.07 E, 32.02 N; N31E078 at 78.17 E, 31.37 N; N32E078 at 78.62 E, 32.07 N). 6 real-road pairs per tile, 6 to 16 km, windiest first.
Set-up: hazard = Random Forest trained on the home-tile inventory (a5 cache, 14 terrain features), applied without any target landslide record. Road preference (RSF) fitted in a second window of the same tile that does not overlap the test window (7,000 to 7,300 road cells). Flood = screening index, land cover = WorldCover, population = WorldPop, protected areas = OSM HP extract. Baseline rain only (the rain model is not tested in Lahaul and Spiti). Costs are A2 placeholder relative units.
| Measure | Home | N32E077 | N31E078 | N32E078 |
|---|---|---|---|---|
| Real road dominated by the front (pairs) | 0/6 | 0/6 | 0/6 | 0/6 |
| Presets dominated (share) | 0.15 | 0.33 | 0.06 | 0.33 |
| Cheapest front route, cost / real road (median) | 0.37 | 0.27 | 0.18 | 0.47 |
| Lowest-risk front route, risk / real road (median) | 0.60 | 0.65 | 0.78 | 0.62 |
| Weight space won by the top route (mean share of 5,000 Dirichlet draws) | 0.38 | 0.49 | 0.38 | 0.56 |
| Equal weights pick the most robust route (pairs) | 3/6 | 5/6 | 5/6 | 5/6 |
| Distinct routes picked by the five placeholder stakeholders (mean) | 2.2 | 2.0 | 2.0 | 1.7 |
Reading: in all 24 pairs the real road is not on or above the front, and both the cheapest and the lowest-risk front routes beat it. The weights matter less than in the home area (one route wins 38 to 56% of weight space). Caveats: relative units on placeholder rates; real roads include legacy alignments; the hazard map comes from the home tile; in the N32E078 window there are about 120 people and no mapped protected area, so the people-served and environment objectives carry almost no information there. Files: a7/results/twin_report_<tile>.json, twin_tile_<tile>_summary.csv, twin_tiles_summary.csv/json, twin_tiles_pairs.csv. In the console the three regions appear in the Integrated tab's "Scenario or region" selector (a7/a7_export.py adds them to site/twin_data.json).

## Not done
- Edge tiles (about 5% of HP): N32E075, N33E076, N30E076, N31E075 are not downloaded (`python3 fetch_hp_full.py --edges` on the Mac).
- A rain input for the cold-desert tiles (monsoon rainfall is low in Spiti and Lahaul; the rain-driven part of hazard is not tested there).
- Pareto/stakeholder routing in whole-tile or corridor-level windows (the twin runs in one 0.3 degree window per tile) and rain-scaled scenarios for the new tiles.
- Real hill-road BoQs and located damage records for any tile outside the home area; stakeholder weights remain placeholders.
