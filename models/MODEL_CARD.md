# Landslide hazard models (Random Forest) - current status
Three models exist. Which one is used where is stated first, because the older cards (`MODEL_CARD_small_box.md`, `MODEL_CARD_tile_experiment.md`) describe earlier stages.

| Model | Training points | Used for |
|---|---|---|
| Small-box RF | 205 inventory landslides in 76.15-76.45 E, 32.05-32.35 N | The deployed twin hazard map and the baseline routing results (A1-A9) |
| Tile RF (M0, inventory only) | 710-718 inventory landslides in tile N32E076 | Baseline in the tile and union tests |
| Union RF (M2, planning hazard) | inventory 710 + GSI probable sites 3,860 + Bhuvan 2023 polygons 1,111 (one point per polygon, one per 30 m cell) | Planning hazard for unbuilt roads; the sensitivity routing runs (`a8_union_routes.py`) |
**Features (14, all from the Copernicus 30 m DEM):** elevation, slope, curvature, tri, aspect_sin, aspect_cos, flow_acc_log, twi, plan_curv, profile_curv, relief, tpi, spi_log, dist_stream. No rainfall, geology or land-cover input.
**Evaluation:** 5-fold cross-validation with 3 km spatial blocks, five random draws of non-landslide cells (within 10 km of a positive and at least 200 m from one), 200 trees.

| Test set (AUC, mean over 5 seeds) | M0 inventory only | M1 inventory + GSI | M2 union |
|---|---|---|---|
| Inventory | 0.880 | 0.835 | 0.846 |
| GSI probable sites | 0.725 | 0.837 | 0.830 |
| Bhuvan 2023 polygons | 0.851 | 0.802 | 0.863 |
Sites more than 1 km from a mapped road (GSI): M0 0.584, M1 0.815, M2 0.813 (+0.23, all 5 seeds). Near roads (300 m) on the inventory: M0 0.770, M2 0.752. The far-from-road criterion was added after the first union result and is disclosed as post hoc in `docs/A10.md`.
Earlier checks: tile-level RF AUC 0.828 +/- 0.004 (inventory, 3 km blocks); the small-box map scored 0.60-0.68 on GSI and Bhuvan sites it was not trained on (`docs/GSI_SITES.md`).
**Why the union is the planning model:** the inventory is road-biased (events are recorded where people travel), so an inventory-only model learns reporting as much as terrain. Adding imagery-interpreted catalogues removes most of that bias away from roads, at a cost of 0.034 AUC on the inventory itself (M2 fails the original admission rule, which required no loss on the inventory).
**Limits:**
- GSI sites are imagery-interpreted and not field-verified; about 12.5% are road-cut slopes. Bhuvan polygons are merged WMS-tile vectors (about 40 m), so their counts and areas are not those of the original inventory.
- Non-landslide cells are random inside the surveyed domain, not surveyed absences. Scores are relative susceptibility, not a yearly failure probability.
- Routing sensitivity: on the union map the real road looks more hazardous than on the inventory map (92-100% of pairs have a less hazardous router alternative, against 42-50%). That is map dependent and could not be separated with the data available.
- Coverage: seven DEM tiles, 94.6% of HP by area (N30E077, N31E076, N31E077, N32E076, N32E077, N31E078, N32E078). Trained on the home tile only; transfer to the three new tiles (Lahaul, Kinnaur, Spiti) is tested in `docs/WHOLE_HP.md`: GSI sites AUC 0.78-0.89 for the union model against 0.56-0.59 for the inventory-only model; Bhuvan 2023 polygons are not predicted there (0.50-0.54 in Kinnaur and Spiti); elevation carries much of the transfer. Four edge tiles (about 5% of HP) are not downloaded.
- Hazard enters at most about 9% of the lifecycle cost, so route choice is weakly sensitive to it (`docs/A2_A3.md`, `docs/A8.md`).

## Union model on all seven tiles (added 2026-12-04)
Leave-one-tile-out AUC (train on six tiles, test on the seventh; a10/a10_hazard_alltiles.py): inventory 0.71-0.98, GSI probable sites 0.74-0.91 for M2, Bhuvan 2023 0.52-0.82. M2 (with GSI and Bhuvan labels) is better than M0 on GSI sites in the thin-inventory tiles (N32E077 0.60 to 0.83, N31E078 0.64 to 0.86, N32E078 0.71 to 0.91). Bhuvan 2023 stays near chance in Kinnaur and Spiti (0.52-0.53). Full table in docs/WHOLE_HP.md.
