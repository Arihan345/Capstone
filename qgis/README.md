# QGIS package

Open `capstone_alignment.qgz` in QGIS 3.x (keep the `layers/` folder next to it). All layers are EPSG:4326.

Layers:
- `layers/capstone_routes.gpkg`: `routes_108` (108 test routes by method), `existing_road` (OSRM), `sentinel_scars_2021_2025` (23 scar patches from the Sentinel-2 change detection), `landslide_inventory` (recorded landslides in the study area).
- `layers/hazard_susceptibility.tif`: random-forest landslide susceptibility, 0 to 100 (outputs of the hazard model, rescaled and resampled to the DEM grid).
- `layers/hillshade.tif`, `slope_deg.tif`, `dem_m.tif`: from Copernicus GLO-30 (30 m), clipped to the study area. Slope is rounded to whole degrees, elevation to whole metres.

The project file was written without QGIS installed, so styles may need one look on first open. The UTM 43N route shapefile is in `a8/results/export/`. Step-by-step use for inspection and maps: `docs/QGIS_STEPS.md`.
