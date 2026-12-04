# A1 results: learned road behaviour (held-out quadrants, 5 seeds)

Reproduce: `python rebuild.py` (or `python a1/a1_tile_prep.py && python a1/a1_eval.py`). Raw tables are in `a1/results/`.

## Setup
- **Roads:** 3,761 OSM roads of classes motorway to tertiary and unclassified/residential (service and living-street excluded), tile 76-77 E, 32-33 N.
- **Held-out test:** the tile is split at 76.5 E and 32.5 N. For each quadrant the model is trained on roads in the other three and tested on random real-road trips (6-20 km, shortest path along real roads, 30 per quadrant per seed). The study area lies in the SW quadrant.
- **Hazard layer:** retrained per fold without that quadrant's landslides, so no landslide label from the test quadrant reaches a feature.
- **Seeds:** 5. Each seed changes the test trips and the training samples. 575 trips per method (115 per seed).
- **Metric:** corridor F1 at 150 m between the predicted route and the real road. Mean over seeds, with the spread of seed means.

## Held-out quadrants

| Method | F1 @150 m | sd over seeds | F1 @300 m | Precision | Recall |
|---|---|---|---|---|---|
| Shortest path | 0.190 | 0.014 | 0.331 | 0.212 | 0.176 |
| Calibrated on 10 study-area roads | 0.343 | 0.020 | 0.545 | 0.366 | 0.327 |
| Hand-set weights | 0.375 | 0.021 | 0.596 | 0.391 | 0.363 |
| Learned, terrain only | 0.348 | 0.021 | 0.546 | 0.359 | 0.341 |
| Learned, terrain + land cover (all classes) | 0.469 | 0.017 | 0.665 | 0.486 | 0.456 |
| Learned, terrain + land cover, no built-up or bare | 0.442 | 0.013 | 0.629 | 0.461 | 0.428 |

Paired differences on the same trips (95% interval over trips; the 5 seeds reuse one road network, so these intervals are optimistic):
- Learned + land cover (all classes) minus hand-set: **+0.094** (0.078 to 0.111), better on 5 of 5 seeds.
- **Circularity-safe version** (built-up and bare ground removed, because WorldCover marks the road surface itself as built-up or bare) minus hand-set: **+0.067** (0.051 to 0.083), 5 of 5 seeds. This is the claim to use.
- Learned, terrain only, minus hand-set: -0.027 (-0.039 to -0.016). Terrain alone does not beat the hand-set weights.

## Study area (50 trips, both ends inside 76.15-76.45 E, 32.05-32.35 N)

| Method | F1 @150 m | sd over seeds |
|---|---|---|
| Shortest path | 0.232 | 0.064 |
| Hand-set | 0.293 | 0.034 |
| Calibrated on the 10 roads | 0.330 | 0.039 |
| Learned + land cover (all classes) | 0.401 | 0.080 |
| Learned + land cover, circularity-safe | 0.303 | 0.085 |

With the circularity-safe features, the learned model is **not distinguishable from hand-set weights in the study area** (+0.011, interval -0.064 to 0.083). Only 50 trips overlap heavily, so this test is weak.

## Findings
1. Learning from real roads helps on unseen terrain, but the gain comes from **land cover**, not from terrain. Nearly a third of the gain (0.094 to 0.067) disappears when the classes that contain the road itself are removed.
2. **The landslide-hazard layer does not help routing.** Removing it changes F1 by +0.013 (the model without it is slightly better). Its positive weight in the first run reflects inventory bias, since landslides are recorded along roads, not engineers choosing risky ground. For routing it fails the admission test; it stays in A2 and A3 where it measures risk.
3. The 10-road calibration generalises worse than hand-set weights outside its own area (0.343 vs 0.375).
4. Length ratio of learned routes is 0.89 of the real road, and Frechet distance about 1.1 km. Routes are close in corridor, not in detail.

## Not done
- Neural inverse-reinforcement model (scope says only "if data allows").
- The 113-factor catalogue as candidate features: only 6 terrain features and land cover were tested.
- Whole-district hold-out: quadrants of about 55 km were used instead.
- Reference roads are OSM, so village lanes and mapping errors are in the labels; no hand audit of a sample yet.

---
Update 30 Nov 2026: the numbers above were produced with the first router (no climbing charge). With the gradient-aware router (`GRADEAWARE=1 python a1/run_a1.py`, outputs in `a1/results/*_gradeaware.*`) the conclusion holds with a smaller margin: RSF + land cover F1 at 150 m 0.445 vs hand-set 0.401 (before: 0.458 vs 0.402); calibrated 0.415 (before 0.374); RSF terrain 0.393 (before 0.357); shortest path 0.182 (unchanged). See `docs/A7.md`.
