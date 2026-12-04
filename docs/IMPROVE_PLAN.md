# Improvement plan: six items (A8)

Written 30 Nov 2026 before implementation. Each item lists the evidence it rests on, what is built, how it is tested, and what it will NOT claim.

## Sources found
| Topic | Source | What it gives us |
|---|---|---|
| Hairpin criteria | IRC:52-2019 cl. 6.10 and Table 6.12 (law.resource.org/pub/in/bis/irc/irc.gov.in.052.2019.pdf) | Hairpin: min inner radius 14 m, transition 15 m, max gradient 2.5%, min 60 m between hairpins, design speed 20 km/h. Gradients (mountainous/steep >3000 m): ruling 5, limiting 6, exceptional 7%; steep <=3000 m: 6/7/8%. Cl. 5.1.4: avoid series of hairpins on one hill face. |
| Hairpin design method | Ciampa and Olita, Infrastructures 7(9):112, 2022; ASCE J. Transp. Eng. 116(5), 1990 (hairpin as a way to lengthen the alignment and correct gradient) | Hairpins are the standard device for gaining height, so shortfall length is a legitimate input to a hairpin plan. |
| Alignment cost structure | Hirpa, Hare, Lucet et al., TR-C 2016 (arXiv 1602.01379); Mondal, Lucet, Hare 2015 | Cost = earthwork (cut, fill, waste, borrow, by volume) + length-based utility cost. |
| Earthwork formula check | FAO Forest Engineering road manual, section 4.4 (fao.org/3/t0579e) | Worked example: 6 m subgrade, 30% side slope, 1.5:1 fill, 0.5:1 cut, 20% shrinkage = about 2100 bank m3/km for a balanced section. Used to test our cross-section formula. |
| Real hill-road quantities and rates | NHIDCL DPR cost estimates, NH-510 Sikkim km 0-16 and 16-32.5 (nhidcl.com tenders, 2017) | Formation cutting about 70,000 m3/km, protection works about 900 Rm/km, cross-drainage 4.4 to 5 per km, and the cost split between formation, protection, cross-drainage and pavement. A reference class for structure proportions. It is Sikkim 2017, NOT HP PWD. |
| Cost uncertainty | Fagnant and Kockelman, TRR 2303, 2012; NASEM guidebook (nap 24680) on sensitivity testing and Monte Carlo; Paunescu et al., ROS 2021 (GIS one-at-a-time sensitivity for transport routes); minimax robust alignment, IEEE 2022 | One-at-a-time plus Monte Carlo is the accepted pair; robust methods report rank stability, not only point values. |
| Spatial validation | Kumar, Walton, Santi, Luza, Remote Sensing 17(2):213, 2025; Quiroz, EGUsphere-2026-1318; Nhess 26:4675, 2026 | Random CV overstates landslide-model skill because of spatial autocorrelation; report block-CV beside random CV. |
| Bootstrap | Efron and Tibshirani, An Introduction to the Bootstrap (cluster bootstrap over pairs, because the two presets on one pair are not independent) | Percentile intervals. |

## Item 1. Cost sensitivity (a8/a8_sensitivity.py)
Built: (a) one-at-a-time tornado over every rate (x0.5 and x2); (b) 300 Latin-hypercube draws over all rates (log-uniform x0.4 to x2.5); (c) route ranking per draw across the 8 presets plus the real road. Outputs: Kendall tau of ranking against the baseline ranking, share of draws in which the planner's route stays cheaper than the real road, and break-even multiplier per rate (how far a rate must move before the order flips).
Tested: determinism (fixed seed), baseline draw reproduces baseline ranking exactly.
Will not claim: that any absolute cost is right. Only whether conclusions depend on the placeholders.

## Item 2. Confidence intervals and spatial validation (a8/a8_ci.py, a8/a8_spatial_cv.py)
Built: cluster bootstrap (resample pairs, 2000 draws) for the headline metrics in a7/results/gradient_test.csv: length ratio, dips per km, share above 13%, corridor F1, feasible share, cost and risk ratios. Block-CV vs random-CV AUC for the landslide random forest at several block sizes.
Tested: bootstrap of a constant column returns a zero-width interval; CV folds do not share a block.
Will not claim: significance with 24 pairs beyond what the intervals show.

## Item 3. Hairpin insertion (a8/a8_hairpin.py)
Built: for each route, find the stretches where the required length (rise or fall divided by the design gradient) exceeds the length available; for each stretch solve for the minimum number of hairpins so that legs stay at or below the design gradient, hairpins stay 60 m apart, hairpin arcs are at or below 2.5%, and the leg length does not exceed what the hillside allows. Report hairpins per km, added length, spacing and series-on-one-face flags, and unresolved stretches. This is a design-level plan (counts, lengths, locations), not a drawn layout on the terrain.
Tested: unit tests on a synthetic ramp with known answer; the added length equals the old shortfall to within the hairpin arc length.
Will not claim: constructible geometry. A surveyor lays out the actual bends.

## Item 4. Structure-aware cost model (a8/a8_cost.py)
Built: per-30 m cross-section from the DEM: side slope across the route, balanced cut and fill with shrinkage (formula validated against the FAO example), full-bench cut with breast and retaining walls where fill cannot daylight, cross-drainage count (stream crossings plus a minimum spacing), pavement. Rates from the NH-510 reference class, labelled as such.
Tested: FAO example reproduced within 5%; volumes are non-negative and continuous in slope; comparison of route order under the new model against the old model (Spearman).
Will not claim: HP PWD rates. Replace with the schedule when Dr. Chopra sends it.

## Items 5 and 6. Export and console polish (a8/a8_export.py, console edits)
Built: GeoJSON (and KML) per route with profile attributes, a one-page summary per pair, and in the console's two-point mode: GeoJSON download, shareable link for the two points, hazard along the long section.
Tested: GeoJSON loads in geopandas with the right CRS and length; console browser test.
Not built: "compare with the existing road" for arbitrary points, because that needs a road-network router in the browser. It is possible but is a separate piece of work.
