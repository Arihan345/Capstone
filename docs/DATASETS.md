# Datasets used

| Dataset | File | What it is | Used for |
|---|---|---|---|
| Copernicus GLO-30 DEM (surface model) | data/raw/Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif | 30 m elevation, tile 76 to 77 E, 32 to 33 N | All 14 terrain features, routing |
| HP landslide records | data/raw/hp_landslides.csv | 6,539 recorded landslides across Himachal Pradesh; 1,073 rows inside the DEM tile (718 distinct coordinates); 205 distinct inside the study area | Hazard model training (study area only; see EXPERIMENTS.md) |
| Reference roads | data/raw/ref_roads.json | 10 road geometries between Kangra, Gaggal, Dharamshala, McLeod Ganj, Sidhbari, Nagrota Bagwan, Dharamkot, from the OSRM routing service (OpenStreetMap data) | Learning route weights; accuracy tests |
| Existing road | data/raw/existing_road.geojson | Kangra to McLeod Ganj road | Early comparison |
| NASA Global Landslide Catalog export | data/raw/Global_Landslide_Catalog_Export_rows.csv | 11,059 global events | Downloaded, not used in any reported number yet |
| High Mountain Asia landslide catalogue v2 | data/raw/HMA_LS_Cat_2-* | Point and polygon landslide inventory | Downloaded, not used in any reported number yet |

Planned and not yet obtained: OSM road network for Himachal and Uttarakhand, rainfall grids, geology, soil, land cover, PWD schedule of rates, PWD or SDMA damage records.
