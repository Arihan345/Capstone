# A1 extras: OpenStreetMap label audit and neural road-preference model (30 Nov 2026)

Script: `a1/a1_extra.py` (`PYTHONPATH=.:a1 python a1/a1_extra.py 40`, about 3.5 minutes). Outputs: `a1/results/osm_audit_by_class.csv`, `a1_extra_trips.csv`, `a1_extra_paired.csv`, `a1_extra.log`. Evaluation as in A1 (train on three quadrants, route 40 real-road trips in the held-out quadrant, corridor F1 at 150 m, 156 trips) with the gradient-aware router.

## Label audit
3,761 engineered OSM ways (4,775 km) were checked against the 30 m surface model (5-cell smoothing). A way was flagged if its 90th-percentile grade exceeded 25 percent, it was shorter than 60 m, or it was tagged unpaved. 51 percent of ways (57 percent of length) were flagged, but almost all flags are the grade test: 30 percent of ways, including 30 percent of primary and 33 percent of trunk ways, so the surface model's noise, not bad labels, drives it (median 90th-percentile grade is 11 percent on primary roads and 18 percent on unclassified roads). Only 4.3 percent of ways carry an unpaved surface tag, and the surface tag is missing on 83 percent of ways. The audit therefore cannot separate wrong labels from DSM noise; it can only show that the label set is dominated by unclassified roads (46 percent of ways, 53 percent of length).

## Does it matter?
| Road-preference model | F1 at 150 m | Gain vs linear RSF (95% interval) |
|---|---|---|
| Linear RSF + land cover (all labels) | 0.445 | reference |
| Linear RSF + land cover, audited labels (1,839 ways kept) | 0.451 | +0.006 (-0.016 to +0.026) |
| Neural (MLP 32-16) RSF + land cover | 0.443 | -0.002 (-0.021 to +0.017) |
| Neural RSF + land cover, audited labels | 0.445 | 0.000 (-0.018 to +0.018) |

Neither cleaning the labels nor a non-linear model changes the result: all differences are inside the interval. The linear preference model is enough for these features, and label noise is not what limits corridor agreement. The neural model is a resource-selection MLP (same used-versus-available sampling), not full maximum-entropy inverse reinforcement learning, which would need a learned reward trained through the router itself; that remains unbuilt.
