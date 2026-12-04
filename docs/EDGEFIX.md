# Edge fix and re-run (20 Nov 2026)

**Problem.** Terrain features that depend on upstream area (flow accumulation, TWI, stream power, distance to stream) were computed on the study box alone, so cells near the border lost all flow arriving from outside it. A comparison against a 5 km buffered DEM showed 2-3% of cells moved by more than half a standard deviation in these features (flow accumulation 2.4%, distance to stream 3.3%); slope, elevation and curvature barely moved. The home tile has no missing DEM cells, so `onto_grid` itself was not the cause.

**Fix.** `grid.onto_grid_buffered` and `features.build_stack_buffered` compute features on a DEM grown by 170 cells (about 5 km) on every side, then crop to the box. All scripts that build the stack now call it. Where a tile has no DEM beyond its edge the buffer is empty and the tile border stays biased; that cannot be fixed without neighbouring DEM tiles.

**Effect on headline numbers** (before -> after; the conclusions do not change):
| Quantity | Before | After |
|---|---|---|
| Hazard RF spatial-CV AUC | 0.868 | 0.872 |
| Whole-tile F1@150 m, learned terrain + land cover | 0.469 | 0.461 |
| Whole-tile F1@150 m, hand-set | 0.375 | 0.377 |
| Learned minus hand-set, whole tile (5 of 5 seeds) | +0.094 | +0.084 |
| Circularity-safe learned minus hand-set | +0.067 | +0.064 |
| Study-area F1@150 m, learned terrain + land cover | 0.401 | 0.364 |
| Study-area F1@150 m, circularity-safe | 0.303 | 0.268 |
| A2 learned route NPV (real road = 1.0) / F1 | 0.50 / 0.446 | 0.492 / 0.448 |
| Admission seed sd (gain threshold) | 0.043 | 0.0437 |

Geology and water still fail admission. The tables in `docs/A1_RESULTS.md` and `docs/A2_A3.md` quote the old numbers; use this table where they differ. The A5 transfer tiles use their own pipeline and were not re-run.

## A5 and A6 re-run (28 Nov 2026)
Hazard transfer (A5) and the route transfer tile layers were rebuilt on the buffered DEM, and the district hold-out (A6) was re-run. Conclusions did not change.
| Result | Before | After |
|---|---|---|
| Hazard transfer AUC, RF, N30 E077 / N31 E076 / N31 E077 | 0.681 / 0.778 / 0.636 | 0.686 / 0.778 / 0.638 |
| Route transfer, learned minus hand-set F1, same three tiles | +0.079 / +0.072 / -0.049 | +0.074 / +0.070 / -0.048 |
| District hold-out, mean AUC: RF / FR / RF without elevation | 0.772 / 0.731 / 0.698 | 0.772 / 0.730 / 0.697 |
Old outputs are kept in `results_before_a5a6/`. Rain transfer does not use the DEM and was not re-run.
