# Experiments with results

## 1. Hazard model, study area (the model in use)
Random Forest, 14 terrain features, 205 recorded landslides plus equal random non-landslide points. Spatial-block cross-validation (3 km blocks), five random draws.
AUC 0.868 ± 0.015 (XGBoost 0.856 ± 0.022). See models/MODEL_CARD.md.

## 2. Does 3.5 times more training data help? No.
Trained on all 718 distinct landslides in the whole DEM tile (negatives within 10 km of a record). Scored only on study-area points, with 3 km blocks held out, same test points for both models:

| Training data | AUC (mean of 5 draws) |
|---|---|
| Study area only | 0.851 |
| Study area plus the rest of the tile | 0.828 |

Paired difference -0.024 with spread 0.027, so no gain and possibly a small loss. Training with no study-area points at all and testing inside it gives AUC 0.785 ± 0.030. Likely reasons: the other districts differ in terrain and in how landslides were recorded, and the extra non-landslide points sit in different terrain. Details: models/MODEL_CARD_tile_experiment.md, compare_more_data.py.
Decision: keep the study-area model. More data from elsewhere needs better features (geology, rainfall, land cover) before it can help.

## 3. Route weights learned from real roads
Ten reference roads, 5-fold over roads, F1 within 150 m (mean of held-out roads): shortest path 0.131, hand-set weights 0.229, learned 0.315. Learned beats hand-set on 7 of 10 roads; one short road supplies much of the gain (mean gain 0.086, or 0.038 without it). The roads share segments, so this is a pilot figure.

## 4. Lifecycle cost versus accuracy
On Kangra to McLeod Ganj the learned route matches the real road best (F1 0.42, in-sample) but has the highest lifecycle cost of the cost-aware views (765 against 454 for the lifecycle route). All cost rates are placeholders in relative units.
