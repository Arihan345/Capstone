# QGIS: what to do in about an hour

Goal: make the report's QGIS statements true (inspection of intermediate outputs, cartography) and add two or three maps to the report.

1. Install QGIS 3.34 LTR or newer from qgis.org (about 10 minutes). Open `qgis/capstone_alignment.qgz`. If layers show a red "?" mark, use Project > Properties > Layers or the Data Source Manager to point them to `qgis/layers/`.
2. Inspect (15 minutes), and note in one line each what you saw:
   - Turn on the hazard layer over the hillshade. Do the high-susceptibility areas follow steep slopes and gullies?
   - Turn on the recorded landslides and the Sentinel scars. Do scars fall in high-hazard areas, and near roads?
   - Zoom to the existing road and the 108 routes. Do Shortest and the learned routes differ where you expect?
3. Make three maps with Project > New Print Layout (20 to 30 minutes), each with title, legend, scale bar, north arrow, coordinate grid:
   - Map 1: routes by method over hillshade for one origin-destination pair.
   - Map 2: hazard susceptibility with the recorded landslides.
   - Map 3: Sentinel scar patches over hazard, with a close-up inset of one patch.
   Export each with Layout > Export as Image (PNG, 200 dpi).
4. Send the PNGs to Claude (or put them in `~/dev/Capstone/qgis/maps/`) and they go into the report as figures with captions.
