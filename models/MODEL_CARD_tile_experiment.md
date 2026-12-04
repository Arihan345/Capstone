# Landslide hazard model (Random Forest)
**Task:** score each 30 m cell by how much it resembles recorded landslide locations (susceptibility, 0 to 1).
**Training data:** 718 recorded landslides inside the Copernicus 30 m DEM tile (76.0 to 77.0 E, 32.0 to 33.0 N, mostly Chamba and Kangra), plus an equal number of random non-landslide cells within 10 km of a recorded landslide and at least 200 m from one.
**Features (14):** elevation, slope, curvature, tri, aspect_sin, aspect_cos, flow_acc_log, twi, plan_curv, profile_curv, relief, tpi, spi_log, dist_stream.
**Evaluation (five random draws of non-landslide points):**

| Model | Spatial-block AUC | PR-AUC | Brier | Transfer AUC (train outside study area, test inside) |
|---|---|---|---|---|
| RF | 0.828 ± 0.004 | 0.790 ± 0.010 | 0.167 ± 0.002 | 0.785 ± 0.030 |
| XGB | 0.823 ± 0.005 | 0.786 ± 0.015 | 0.173 ± 0.002 | 0.752 ± 0.032 |

Spatial-block AUC uses 5-fold cross-validation with 3 km blocks, so nearby points are never in both train and test. Transfer AUC trains without any point inside the Dharamshala study area and tests on the points inside it (about 295 samples).
**Top features:** elevation (0.253), relief (0.112), tri (0.074), dist_stream (0.069), slope (0.068).
**Limits:** inventories are denser near roads and settlements; non-landslide points are random cells inside the surveyed domain, not surveyed absences; the score is relative susceptibility, not a yearly failure probability; no rainfall, geology or land-cover input yet.
