# Landslide hazard model (Random Forest)
**Task:** predict the chance that a 30 m cell resembles recorded landslide locations (susceptibility, 0 to 1).
**Training data:** 205 recorded landslides inside the study area (76.15 to 76.45 E, 32.05 to 32.35 N) and an equal number of random non-landslide points at least 200 m away; Copernicus 30 m DEM.
**Features (14):** elevation, slope, curvature, tri, aspect_sin, aspect_cos, flow_acc_log, twi, plan_curv, profile_curv, relief, tpi, spi_log, dist_stream.
**Evaluation:** 5-fold cross-validation with 3 km spatial blocks (no nearby points in both train and test), repeated over five random draws of the non-landslide points.

| Model | AUC | PR-AUC | Brier |
|---|---|---|---|
| RF | 0.872 ± 0.015 | 0.839 ± 0.030 | 0.146 ± 0.009 |
| XGB | 0.856 ± 0.022 | 0.805 ± 0.047 | 0.167 ± 0.014 |

**Top features:** elevation (0.176), tri (0.134), slope (0.134), relief (0.131), dist_stream (0.061).
**Limits:** the inventory is denser near roads and settlements (reporting bias); non-landslide points are random, not surveyed; susceptibility is not a probability of failure per year; no rainfall input yet.
