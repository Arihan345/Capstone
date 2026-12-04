# HP disaster damage memoranda (Revenue Dept, DMDM Cell) 2020 to 2026 and related files (user-supplied, 4 Dec 2026)
Series saved to data/raw/damage/hp_pwd_disaster_loss_by_year.csv. These are state CLAIMS for central assistance (NDRF/SDRF), not audited spend; in 2025 the claim was Rs 3,009.86 Cr but only Rs 441.86 Cr qualified under MHA temporary-restoration norms.
2025 unit norms in the memorandum: major district road Rs 1.25 lakh/km, rural road Rs 0.75 lakh/km (temporary restoration, hilly), bridge washed away Rs 150 lakh, bridge damaged Rs 10.4 lakh, culvert Rs 0.75 lakh, debris clearance Rs 173.40/m3 (15.30 million m3). The debris rate is consistent with SOR excavation Rs 131 to 235/m3.
Mean PWD loss 2017 to 2026 about Rs 1,320 Cr/yr; 2023 to 2026 about Rs 2,279 Cr/yr. Network excl NH about 39,100 km (2025 memo).
The district table (Annexure III, 'District wise detail of roads damages') and the circle table are parsed (see the district check below); they give counts, closures and Rs loss per district or PWD circle, not locations. HPSCCC 2023 post-monsoon inventory (report only): 13,569 landslides mapped from LISS-IV, 286 of 290 field points verified; Kangra 4,027, Mandi 2,169, Solan 1,930. Polygons are not in the attached report.
Not useful for the model: NHIDCL annual report 2024-25 (no HP unit costs found), MIS report of NH projects (no cost column), READY-HP REOI (building consultancy).

## District check of the hazard model against 2025 PWD road-damage claims (a10/a10_damage_district.py)
12 districts, one monsoon (2025 Memorandum of Losses, Annexure III). Hazard = home-tile RF map, mean along OSM roads inside the seven DEM tiles (out of sample on six tiles; the home-tile map is the project's own). Spearman rank correlation, permutation p (5,000 shuffles):
| district-level measure | rho | p | n |
|---|---|---|---|
| mean hazard vs claimed loss (Rs lakh) | 0.39 | 0.22 | 12 |
| mean hazard vs loss per OSM km | 0.39 | 0.21 | 12 |
| mean hazard vs roads closed | 0.46 | 0.13 | 12 |
| share of road km with hazard > 0.5 vs loss per km | 0.36 | 0.25 | 12 |
| mean hazard (outside home tile) vs loss per km | 0.28 | 0.41 | 11 |
| OSM road km covered vs claimed loss (exposure only) | 0.75 | 0.008 | 12 |
Reading: the sign is right in every row, but none of the hazard correlations is significant with 12 districts, so this check neither confirms nor contradicts the hazard map. The one significant link is exposure: districts with more road length claim more loss, which a hazard map should not be expected to explain. Limits: one season; claims are state requests, not audited spend (Rs 3,009.86 Cr claimed, Rs 441.86 Cr under MHA norms); the damage depends on that year's rain pattern (Mandi, Shimla, Kangra, Chamba took the monsoon of 2025); Chamba and Lahaul-Spiti are only partly covered by the seven tiles (N33 tile missing), which inflates their loss per km; Una has high loss with low hazard because its roads sit in plains and river-flood damage is not a slope-failure hazard. Use it as a plausibility check only. Output: a10/results/damage_district.csv/.json.
