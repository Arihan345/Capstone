# Climate-Resilient Mountain Road Alignment: A GIS and ML Decision-Support Framework
## Case study: Kangra to McLeod Ganj, Dharamshala, Himachal Pradesh

*Draft v2. Every number below comes from `python run_pipeline.py` (outputs in `output/`). v1 is kept as `report_draft_v1.md`.*

## 1. Objective and scope
Screen alternative road alignments between Kangra town (about 636 m) and McLeod Ganj (about 1,690 m) by combining a data-driven landslide susceptibility model, grade-constrained least-cost routing with earthwork and crossing terms, and multi-criteria ranking. The tool supports early-stage corridor screening. It is not a detailed design tool. It is an interpretive decision-support layer (an interactive map), not a live, continuously updated digital twin.

## 2. Literature basis
AI and GIS methods for road alignment are reviewed in Agrawal et al. (2025, *Artificial Intelligence Review*), which covers 157 studies and notes that deep learning for alignment is under-explored. Landslide susceptibility has been used to compare new and existing roads (Shi 2022; Kadi et al. 2021) and its weight uncertainty quantified on road networks (Basheer et al. 2022). Least-cost AI routing with grade, radius and cut/fill constraints is demonstrated for forest roads (Petkovic et al. 2026). Factors affecting alignment were compiled into a 113-item catalogue (`Road_Alignment_Factor_Catalogue.xlsx`); this study implements the terrain, geometry, earthwork and crossing subsets that can be derived from a DEM. *Check each citation against the original before submission; several were read at abstract level only.*

## 3. Data
| Layer | Source | Notes |
|---|---|---|
| Terrain | Copernicus GLO-30 DEM, resampled to a 30 m grid (EPSG:32643) | Study area 76.15-76.45 E, 32.05-32.35 N |
| Landslide inventory | GSI-sourced Himachal Pradesh inventory (Mendeley Data, DOI 10.17632/mxpg845z62.1) | 6,539 points statewide; 205 unique points inside the study area |
| Negatives | Random cells at least 200 m from any recorded landslide, 1:1 with positives | |
| Existing road | OSRM route between the same end points | Used for comparison only |

Two news-report catalogues (NASA Global Landslide Catalog and its High Mountain Asia subset) were evaluated and rejected: only 13 points fall in the study area and most are located to 5-25 km, too coarse for a 30 m model.

## 4. Method
1. **Terrain features (14):** elevation, slope, mean/plan/profile curvature, ruggedness, relative relief (about 510 m window), topographic position, aspect (sine/cosine), log flow accumulation, topographic wetness index, stream power index, distance to DEM-derived streams.
2. **Landslide susceptibility:** Random Forest (primary) compared with XGBoost; probability raster over the study area.
3. **Cost surface and routing:** Dijkstra on an 8-connected grid. Cells above 30 degrees are infeasible. Steps above 25% grade are forbidden and steps above 6% are penalised (IRC hill-road ruling gradient; *confirm clause*). Added terms: an earthwork proxy from the cross-slope component, a bridge/culvert penalty on entering a stream cell, and an optional discount for following the existing road. Four weightings of construction versus risk were run.
4. **Alignment metrics:** length, directness, grade over 150 m windows, cumulative rise, turning per km, sharp bends (heading change above 60 degrees within about 150 m), grade reversals (swing of 10 m or more), earthwork index (relative, not a volume), stream crossings, susceptibility exposure. *Bend and reversal thresholds are this study's choices, not IRC values.*
5. **Ranking:** AHP with eight criteria, a consistency check and a weight-perturbation sensitivity test, applied only to distinct alignments (routes at least 95% covered by another were treated as duplicates). The importance levels behind the AHP matrix are the author's judgment.

## 5. Results
**Susceptibility model.** Spatial block CV (3 km blocks), repeated over five negative-sampling seeds:

| Feature set | Mean AUC | sd |
|---|---|---|
| 9 original features | 0.860 | 0.016 |
| 14 features | 0.868 | 0.014 |

The 0.008 difference is smaller than the seed-to-seed spread, so the added features are justified on engineering grounds, not on accuracy. XGBoost scored lower (single run 0.847 vs 0.872 for Random Forest). Relative relief (0.14) ranked second in importance after elevation (0.18). Random 5-fold AUC (0.89) and a random hold-out (0.93) are optimistic because of spatial autocorrelation and are not reported as headline figures.

**Alignments.** Cheapest, Balanced and Road-reuse followed essentially the same corridor (98-100% mutual overlap within 150 m). Only the Safest weighting produced a different alignment, sharing about half its length with the others. The analysis therefore yields one main corridor and one variant, not three or four independent options.

| Metric | Main corridor | Direct variant | Existing road |
|---|---|---|---|
| Length (km) | 25.0 | 23.6 | 24.8 |
| Directness (length / straight line) | 1.49 | 1.40 | 1.69 |
| Sharp bends | 15 | 12 | 26 |
| Turning (deg/km) | 215 | 202 | 305 |
| Grade reversals | 3 | 3 | 8 |
| Earthwork index (relative) | 1.47 | 1.61 | 5.64 |
| Stream crossings | 1 | 2 | 5 |
| Mean susceptibility | 0.17 | 0.17 | 0.38 |
| Km in high-risk cells | 2.5 | 2.4 | 10.2 |
| Recorded slides within 150 m | 3 | 3 | 23 |

The Direct variant is about 1.4 km shorter and has fewer bends, but it is not meaningfully safer than the main corridor (2.4 vs 2.5 km in high-risk cells). It ranked first in 76% of 2,000 perturbed weight sets, driven mainly by length and bends.

**Learned routing against real roads (pilot).** Ten reference roads between seven locations around Kangra, Gaggal, Dharamshala, McLeod Ganj, Sidhbari, Nagrota Bagwan and Dharamkot were fetched from the OSRM routing service (OpenStreetMap data), 8.8 to 28.2 km each. Accuracy is the F1 score of the corridor match between a predicted route and the real road within 150 m (and 300 m). Cost parameters were tuned by random search with local refinement on training roads only, and each road is scored with parameters that never saw it (5 folds over roads).

| Method | Precision@150 | Recall@150 | F1@150 | F1@300 |
|---|---|---|---|---|
| Shortest path | 0.157 | 0.117 | 0.131 | 0.232 |
| Hand-set weights | 0.230 | 0.232 | 0.229 | 0.407 |
| Calibrated on real roads | 0.337 | 0.299 | 0.315 | 0.512 |

Per-road standard deviation of F1@150 is 0.14 for the calibrated method. Calibrated beats hand-set weights on 7 of 10 roads (mean paired gain 0.086) and beats shortest path on all 10 (mean 0.184). One short road (Dharamshala to Dharamkot, F1 0.60 against 0.08) contributes much of the gain over hand-set weights; without it the mean gain is 0.038 on 9 roads. Fitting all ten roads gives an in-sample F1@150 of 0.351. This is a pilot: even the calibrated route puts about two thirds of its length more than 150 m from the real road, and the roads share segments, so the test is not independent. Held-out districts and a much larger road set are planned.

**Comparison with the existing road.** The modelled routes overlap the existing road by only about 5% of their length (150 m tolerance). The existing road runs through much higher modelled susceptibility and has many more recorded slides nearby. This should be read as "what the model considers risky about the current corridor", not as proof that the modelled routes are better.

## 6. Limitations (state these in the viva)
- **Ranking is partly circular.** Routes were generated by weighting susceptibility and then ranked with criteria that weight susceptibility heavily. The contribution is the pipeline and the quantified trade-offs, not a claim of a best road.
- **Comparison with the existing road is biased.** The modelled routes were optimised on the same DEM used to score them, and the existing road was not. Grade and climb for the existing road (mean grade 11.8%, cumulative rise 2,150 m against a net climb of about 1,050 m) are inflated by DEM noise and should not be interpreted. Bend and turning counts are limited by 30 m resolution.
- **The router cannot follow the real road.** 16% of the existing road's steps exceed the 25% grade cap and 7% of its cells exceed the 30 degree cutoff on this DSM, so the road-reuse discount had no effect.
- **The existing road serves settlements and traffic that this study does not model.**
- **AHP weights are the author's judgment**, not elicited from practitioners. The perturbation test shows stability, not correctness.
- **Mapping bias.** The inventory is denser near roads and settlements, so part of the signal may reflect where landslides get recorded. Recorded-slide counts near routes are in-sample, not independent validation.
- **Earthwork, bends and crossings are proxies.** The earthwork index is a relative measure, not a volume. Costs are in relative units; no unit rates were used.
- **IRC design checks are incomplete.** Minimum radius, sight distance and hairpin geometry were not enforced.
- **No rainfall, geology, land cover, land acquisition, traffic or social factors.** See the factor catalogue for the full list.
- **No flood or rainfall scenarios** and no live data refresh, so this is not a full digital twin.

## 7. Future work
Add rainfall and climate scenarios, geology and land cover, a lower-noise DEM or LiDAR so the real road is routable, an IRC geometry check (radius, sight distance), costs from the Himachal PWD schedule of rates, multi-objective optimisation (NSGA-II) in place of weight scenarios, and a web-based twin front end.
