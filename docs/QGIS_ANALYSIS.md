# QGIS layers and the route-hazard analysis

Files: `qgis/capstone_alignment.qgz` (project that draws in QGIS 3.x, relative paths), `qgis/layers/` (GeoPackage and rasters), `qgis/load_in_qgis.py` (rebuilds the styled project from scratch if a layer path breaks), `qgis/maps/` (exported figures), `qgis/analysis/route_hazard_zonal.py` (this analysis).

## Route-hazard analysis
The susceptibility surface (0 to 100, the layer drawn in QGIS) was sampled every 30 m along each of the 108 routes (9 methods, 12 pairs). The mean value along the route and the share of its length at or above 50 and 70 are stored in `routes_108` (fields `haz_mean`, `haz_p90`, `share_ge50`, `km_ge50`) so QGIS can label or colour routes by them. The sampled mean agrees with the per-route probability already stored (`mean_landslide_p`): correlation 0.95.

Mean susceptibility along the route, averaged over 12 pairs (lower is safer):

| Method | Mean | Share of length at 50 or more |
|---|---|---|
| Real road | 48.1 | 0.52 |
| Shortest | 45.8 | 0.44 |
| Hand-set | 44.0 | 0.43 |
| Learned (A1) | 47.7 | 0.48 |
| Risk-averse | 44.0 | 0.42 |
| Environment-first | 44.7 | 0.43 |
| Access-first | 45.6 | 0.44 |
| Flood-averse | 46.8 | 0.46 |
| Bypass settlements | 45.5 | 0.45 |

Paired differences (mean of 12 pairs, bootstrap 95% interval, 5000 resamples):
- Risk-averse minus Shortest: -1.8 points [-3.9, -0.2]; lower in 9 of 12 pairs.
- Risk-averse minus Hand-set: +0.05 [-0.6, +0.7]; no difference.
- Learned (A1) minus Hand-set: +3.7 [+1.2, +6.6]; lower in only 1 of 12 pairs.
- Hand-set, Risk-averse and Shortest minus Real road: -4.1, -4.1 and -2.3; every interval includes zero.

## What this means
- No searched method crosses clearly less susceptible ground than the real road; the differences (2 to 4 points on a 0 to 100 scale) are inside the pair-to-pair spread.
- Risk-averse weighting lowers exposure by about 2 points against the plain shortest route and does nothing beyond the hand-set weights, so the hazard weight in the router is a weak lever at this setting.
- The learned router crosses more susceptible ground than the hand-set one. That follows from what it learned: it imitates real roads, which run through hazardous slopes. Better corridor match (A1) and lower hazard exposure pull in opposite directions.
- Twelve pairs and one hazard surface; the surface is the same one that the risk-averse router uses in its cost, so this is not an independent check of hazard avoidance.
