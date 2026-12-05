# Himachal twin: one continuous 2D and 3D view of the whole state (A11, 2026-12-05)

Console tab **Himachal**. Choose two places by name (39 towns) or click two points on the 2D map or on the 3D terrain; four routers plan across the whole state in the browser and a table compares them. Link form: `#hp?a=Kangra&b=Shimla`.

## Data (a11/a11_hp_grid.py -> site/hp_data.json -> data/hp.json)
One lon/lat grid of 972 x 967 cells (about 340 m) built from the seven 30 m tile caches (94.6% of HP by area; N32E075, N33E076, N30E076, N31E075 are not downloaded and show as no-data, so Baddi, Parwanoo, Kasauli, Dalhousie and Nurpur are not selectable).
Layers: elevation, slope (mean and max), hazard (Random Forest trained on the Dharamshala-tile inventory, applied to every tile, no local landslide records), tree and built-up share (WorldCover), river share, existing road class (OSM trunk/primary/secondary = 3, tertiary = 2, other = 1), inside-HP mask (OSM districts). Each layer is zlib-compressed bytes in base64 (4.96 MB in total).
Rebuild: `PYTHONPATH=. python a11/a11_hp_grid.py` (needs the tile caches in models/ and the OSM road files; about 20 s), then `python a4/a4_build_site.py`.

## Routers (a4/hp.js, A* on the 8-neighbour grid, a few seconds for four routes of 150 km)
Cell cost = length x terrain multiplier x gradient penalty (1 + (gradient / reference)^2, taken from elevation steps between cells).
| Method | Existing roads | Hazard weight | Notes |
|---|---|---|---|
| Shortest | no | 0 | mild gradient penalty |
| Follows existing roads | yes (cost x 0.22 / 0.32 / 0.5 by class) | 0 | stands in for the learned road preference of A1 |
| Hazard-averse | no | 10 x hazard^2 | |
| Balanced (suggested) | yes | 5 x hazard^2 | also avoids trees, rivers, settlements |
Table: length, mean hazard, km with hazard >= 0.5, share on existing roads, mean gradient, total climb, highest point, and a lifecycle index (Shortest = 100).

## Limits
- 340 m cells: lengths are shorter than real alignments (no hairpins), and a cell cannot tell a 6% road grade from a 12% one. Corridor-level screening, not alignment design.
- The lifecycle index is a proxy (earthwork grows with gradient squared, upgrading an existing road is cheaper, expected repair grows with hazard squared). It does not use the A2 model or PMGSY rates.
- Hazard outside the home tile is transferred, not validated locally (see docs/WHOLE_HP.md for the AUCs). Rain scenarios are not applied.
- Kangra to Shimla returns 164 to 190 km on the grid for the four methods; the real road is longer.
- Needs a browser with DecompressionStream (Chrome, Edge, Safari 16.4+, Firefox 113+) and WebGL for the 3D view.
