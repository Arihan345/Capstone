# Factor catalogue

148 factors for mountain road alignment, compiled from road-alignment and landslide-susceptibility practice (Hill Road Manual, IRC, IS 1893, landslide susceptibility reviews, alignment optimisation papers). The count is what the literature list came to; it is not matched to any external number.

| Status | Factors | Share |
|---|---|---|
| Used in a reported result | 81 | 55% |
| Tested, not admitted | 10 | 7% |
| Data in hand, not in the model | 3 | 2% |
| Open data or DEM derivation, not yet done | 26 | 18% |
| Needs agency, field or survey data | 28 | 19% |

Covered by data and tested or used: 91 of 148 (61%). Reachable with open data and no agency help: 29 more.

## Terrain (24)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F001 | Elevation | DEM height | USED | Copernicus GLO-30; hazard model and router |
| F002 | Slope angle | degrees from DEM | USED | hazard model, router grade penalty |
| F003 | Aspect (sin) | slope direction | USED | hazard model |
| F004 | Aspect (cos) | slope direction | USED | hazard model |
| F005 | Plan curvature | DEM second derivative | USED | hazard model |
| F006 | Profile curvature | DEM second derivative | USED | hazard model |
| F007 | Total curvature | DEM second derivative | USED | hazard model |
| F008 | Terrain ruggedness (TRI) | local elevation variation | USED | hazard model |
| F009 | Topographic position (TPI) | cell vs 17-cell mean | USED | hazard model, ridge and valley cost |
| F010 | Relative relief | range in 17-cell window | USED | hazard model, router |
| F011 | Ridge indicator | TPI upper tail | USED | router cost |
| F012 | Valley indicator | TPI lower tail | USED | router cost |
| F013 | Topographic wetness index | ln(a/tan b) | USED | hazard model |
| F014 | Stream power index | a x tan b | USED | hazard model |
| F015 | Flow accumulation | D8 upslope cells | USED | hazard model, flood index |
| F016 | Height above nearest drainage | HAND | USED | flood screening index |
| F017 | Cross-slope at the road | slope across the alignment | USED | earthwork and wall indices |
| F018 | Gully and ravine depth | 13x13 closing minus DEM | USED | gully-span charge in the router |
| F019 | Slope length | distance to ridge along flow | FREE | derivable from DEM |
| F020 | Slope shape (convex/concave) | curvature classes | FREE | derivable from DEM |
| F021 | Terrain roughness at road scale | std of slope in 150 m | FREE | derivable from DEM |
| F022 | Insolation | solar radiation model | FREE | derivable from DEM |
| F023 | Distance to ridge line | cells to TPI crest | FREE | derivable from DEM |
| F024 | Landform class | Jasiewicz geomorphons | FREE | derivable from DEM |

## Design (15)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F025 | Ruling gradient | max sustained grade | USED | hard grade 10 percent in the router |
| F026 | Design gradient for lengthening | 8 percent | USED | edge lengthening |
| F027 | Maximum gradient over 90 m | smoothed window | USED | A8 route metrics |
| F028 | Hairpin count | switchbacks at 6 percent | USED | A8 and A7 geometry |
| F029 | Hairpin density per km | count / length | USED | A8 |
| F030 | Development length | road length / straight line | USED | A7 geometry |
| F031 | Minimum curve radius | from path geometry | USED | A7 geometry, benchmarked on real roads |
| F032 | Bends per km | turns over 45 degrees | USED | A1 metrics |
| F033 | Cumulative ascent and descent | sum of climbs | USED | A8 metrics |
| F034 | Share of length above 13 percent | grade exceedance | USED | A8 |
| F035 | Sight distance | stopping and overtaking | AGENCY | needs road-level survey |
| F036 | Superelevation and widening on curves | by radius | AGENCY | design stage detail |
| F037 | Carriageway width class | single, intermediate, two lane | AGENCY | policy choice, not data |
| F038 | Vertical curve length | by grade change | AGENCY | design stage detail |
| F039 | Hairpin layout feasibility | terrain bench width | AGENCY | needs survey |

## Construction (16)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F040 | Cut volume per km | cross-section from cross-slope | USED | A2 and A8 cost |
| F041 | Fill volume per km | cross-section | USED | A2 |
| F042 | Retaining wall length | where cross-slope > 35 deg | USED | A7 hazards |
| F043 | Cross-drainage structures | stream crossings | USED | A8 |
| F044 | Bridge candidates | stream and gully spans | USED | A7 engineering |
| F045 | Tunnel candidates | ridge spurs | USED | A7 engineering |
| F046 | Bypass candidates | settlement avoidance | USED | A7 engineering |
| F047 | Stream crossing count | cells crossing streams | USED | router crossing penalty |
| F048 | Rock versus soil excavation split | by geology | AGENCY | needs rock-mass data |
| F049 | Blasting restrictions | near buildings | FREE | OSM buildings give distance |
| F050 | Borrow and quarry availability | material haul | AGENCY | needs survey |
| F051 | Haul distance for materials | to nearest quarry | AGENCY | needs quarry locations |
| F052 | Workable months per year | 12 - snow months - monsoon | USED | A7 hazards |
| F053 | Access for construction plant | distance to existing road | FREE | OSM roads in hand, derivable |
| F054 | Labour and camp availability | distance to settlements | FREE | OSM places, derivable |
| F055 | Bioengineering and slope protection need | by slope and soil | AGENCY | design stage |

## Slope hazard (14)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F056 | Landslide susceptibility | random forest on 14 terrain features | USED | held-out per quadrant |
| F057 | Past landslide density | kernel on inventory | USED | hazard training labels |
| F058 | Dated landslide events | NASA GLC and HMA catalogue | USED | A3 rain thresholds |
| F059 | Rainfall-triggered shift | logit shift by event rain | USED | A3 |
| F060 | Landslide cost per km | hazard x exposure x repair | USED | A2 lifecycle |
| F061 | Rockfall exposure | steep cells within 100 m | USED | A7 hazards |
| F062 | Avalanche start zones | non-forest 28-55 degree slope above 2600 m | USED | A7 hazards, terrain only |
| F063 | Debris flow potential | channel slope and catchment | FREE | derivable from DEM |
| F064 | Landslide scars from imagery | Sentinel-2 change detection | FREE | open data, not downloaded |
| F065 | Landslide inventory by polygon | mapped extents | HAVE | HMA polygons in hand, not used |
| F066 | Landslide runout | empirical reach | FREE | derivable from DEM |
| F067 | Slope stability factor of safety | geotechnical model | AGENCY | needs soil strength |
| F068 | Past road damage and closures | PWD, SDMA records | AGENCY | missing, needed for hindcast |
| F069 | Road-cut instability history | local records | AGENCY | needs agency data |

## Geology (17)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F070 | Lithology | GLiM first-level class | TESTED-NO | admission test, +0.007 AUC, not admitted |
| F071 | Distance to faults | GEM active faults | HAVE | context only, not priced |
| F072 | Fault density | faults per area | FREE | derivable, extract is sparse |
| F073 | Lineament density | from DEM or imagery | FREE | derivable |
| F074 | Rock weathering grade | field mapping | AGENCY | needs survey |
| F075 | Bedding and joint orientation vs slope | structural data | AGENCY | needs GSI maps |
| F076 | Soil depth and bearing capacity | geotechnical | AGENCY | needs boreholes |
| F077 | Soil clay 0-5 cm | SoilGrids 250 m, g/kg | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F078 | Soil clay 15-30 cm | SoilGrids 250 m, g/kg | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F079 | Soil sand 0-5 cm | SoilGrids 250 m, g/kg | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F080 | Soil sand 15-30 cm | SoilGrids 250 m, g/kg | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F081 | Soil coarse fragments 0-5 cm | SoilGrids 250 m, cm3/dm3 | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F082 | Soil coarse fragments 15-30 cm | SoilGrids 250 m, cm3/dm3 | TESTED-NO | admission test, soil block of 6 layers, +0.016 AUC, below seed spread |
| F083 | Depth to bedrock | SoilGrids | FREE | open data, not downloaded or tested |
| F084 | Seismic zone | IS 1893 zone V | USED | context, does not separate alignments |
| F085 | Peak ground acceleration | hazard map | FREE | open map, not downloaded |
| F086 | Liquefaction susceptibility | soil and water table | AGENCY | needs geotechnical data |

## Hydrology (10)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F087 | Distance to streams | exp(-d/200 m) | USED | router and hazard |
| F088 | Drainage density | stream length per area | FREE | derivable from DEM |
| F089 | Flood screening index | HAND, accumulation, slope, TWI | USED | A7 flood |
| F090 | Permanent surface water | JRC occurrence | TESTED-NO | admission test, +0.014 AUC, not admitted |
| F091 | Flood scenario stage | scaled by rainfall scenario | USED | A7 scenarios |
| F092 | Catchment area at crossings | upslope area | FREE | derivable from DEM |
| F093 | Design discharge at crossings | rational or regional method | AGENCY | needs rainfall intensity and runoff data |
| F094 | River bank erosion | channel migration | AGENCY | needs imagery history |
| F095 | Groundwater and springs | wells, seeps | AGENCY | needs survey |
| F096 | Glacial lake outburst exposure | lake inventory | AGENCY | inventory not available to the sandbox |

## Climate (16)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F097 | Rainfall: same day | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F098 | Rainfall: previous day | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F099 | Rainfall: 3-day total | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F100 | Rainfall: 7-day total | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F101 | Rainfall: 14-day total | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F102 | Rainfall: 30-day total | ln(1 + mm), ERA5 0.25 degree | USED | A3 rain coupling |
| F103 | Season term: cosine of day of year | annual harmonic | USED | A3 rain coupling |
| F104 | Season term: sine of day of year | annual harmonic | USED | A3 rain coupling |
| F105 | Monsoon rainfall scenarios | p90, p95, p99 stage scales | USED | A7 scenarios |
| F106 | 2050 rainfall change | CMIP6 ensemble ratio 1.092 | USED | A9, six NEX-GDDP models |
| F107 | Event rainfall at landslides | ERA5 daily | USED | A3 |
| F108 | Snow cover months | clip((z-1800)/350, 0, 8) | USED | A7, terrain proxy |
| F109 | Observed snow cover | MODIS snow cover | FREE | open data, not downloaded |
| F110 | Freeze-thaw cycles | temperature series | FREE | ERA5, not downloaded |
| F111 | Extreme rain duration | multi-day totals | FREE | CMIP6 wk95 computed, not used in routing |
| F112 | Temperature trend | CMIP6 | FREE | open data |

## Environment (17)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F113 | Land cover: tree cover | WorldCover 2021 class 10, 30 m | USED | router cost; hazard test no |
| F114 | Land cover: shrubland | WorldCover 2021 class 20, 30 m | USED | router cost; hazard test no |
| F115 | Land cover: grassland | WorldCover 2021 class 30, 30 m | USED | router cost; hazard test no |
| F116 | Land cover: cropland | WorldCover 2021 class 40, 30 m | USED | router cost; hazard test no |
| F117 | Land cover: built-up | WorldCover 2021 class 50, 30 m | TESTED-NO | hazard test no; excluded from the router (marks the road surface itself) |
| F118 | Land cover: bare ground | WorldCover 2021 class 60, 30 m | TESTED-NO | hazard test no; excluded from the router (marks the road surface itself) |
| F119 | Land cover: water | WorldCover 2021 class 80, 30 m | USED | router cost; hazard test no |
| F120 | Land cover: herbaceous wetland | WorldCover 2021 class 90, 30 m | USED | router cost; hazard test no |
| F121 | Environment indicator | forest, water, built-up share | USED | A7 env |
| F122 | Tree cover loss along route | tree cells crossed | USED | A7 env |
| F123 | Vegetation index (NDVI) | Sentinel-2 | FREE | open data, not downloaded |
| F124 | Forest reserve and protected area crossing | boundaries | AGENCY | boundaries not obtained |
| F125 | Wildlife corridors | habitat maps | AGENCY | needs agency data |
| F126 | Wetlands and water bodies | mapped extent | HAVE | JRC and WorldCover water |
| F127 | Carbon and tree-felling cost | tree counts | AGENCY | needs forest survey |
| F128 | Heritage and religious sites | mapped points | FREE | partial in OSM |
| F129 | Air and noise impact | traffic model | AGENCY | needs traffic forecast |

## Social (11)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F130 | Population served | WorldPop 100 m within 1 km | USED | A6 and A7 access objective |
| F131 | Buildings near the road | OSM footprints | USED | A2 exposure weight |
| F132 | Hospitals, schools, places | OSM points | USED | A2 exposure |
| F133 | Settlement bypass or connection | distance to places | USED | A7 bypass candidates |
| F134 | Detour and closure resilience | alternative route length | USED | A7 network, traffic proxy |
| F135 | Traffic volume | counts | AGENCY | proxy only, no counts |
| F136 | Land acquisition cost | parcel values | AGENCY | needs revenue records |
| F137 | Land ownership and forest clearance | parcels | AGENCY | needs cadastral data |
| F138 | Households displaced | building footprint overlap | FREE | derivable from OSM buildings |
| F139 | Tourism and economic activity | points of interest | FREE | partial in OSM |
| F140 | Stakeholder weights | five AHP sets | USED | A6 and A7, placeholder judgements |

## Cost (8)

| ID | Factor | Measure | Status | Note |
|---|---|---|---|---|
| F141 | Construction cost | reference rates | USED | NH-510 placeholders |
| F142 | Maintenance cost | per km per year | USED | A2 lifecycle |
| F143 | User cost | vehicle operating and time | USED | A2 lifecycle |
| F144 | Closure cost | detour and delay | USED | A2 lifecycle |
| F145 | Discount rate and horizon | present value | USED | A2 lifecycle |
| F146 | Hardening cost | protection to cut hazard | USED | A9, upper bound |
| F147 | HP PWD schedule of rates | local rates | AGENCY | missing, needed to replace placeholders |
| F148 | Climate hazard weight | 10x on extreme day | USED | A8 Climate-robust router |

## Reading this
- USED means the factor enters a number reported in the final report. TESTED-NO means it went through the admission rule in `a0_admission.py` and did not improve held-out AUC by more than the seed spread.
- AGENCY factors cannot be built from open data. They are the honest limit of the model and the main reason costs stay placeholders.
- The catalogue was compiled from practice and prior reading, not from a single source list. Basis names point to families of sources; add exact citations before use in the report.