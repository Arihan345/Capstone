"""AHP weights and weighted-sum ranking of candidate alignments."""
import numpy as np

def ahp_weights(M):
    vals, vecs = np.linalg.eig(np.asarray(M, float))
    w = np.abs(vecs[:, np.argmax(vals.real)].real)
    return w / w.sum()

def consistency_ratio(M):
    M = np.asarray(M, float); n = len(M)
    lam = max(np.linalg.eigvals(M).real)
    ri = {3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}.get(n, 1.45)
    return ((lam - n) / (n - 1)) / ri   # < 0.10 is acceptable

def rank(table, weights, benefit):
    """table: (alts, criteria) raw values. benefit[j]=True if higher is better. Returns scores."""
    t = np.asarray(table, float)
    n = (t - t.min(0)) / np.where(np.ptp(t, 0) == 0, 1, np.ptp(t, 0))
    n = np.where(np.asarray(benefit), n, 1 - n)
    return n @ np.asarray(weights)


CRITERIA = ["length_km", "mean_susceptibility", "km_high_risk", "km_over_8%_grade", "rise_m",
            "sharp_bends", "earthwork_index", "stream_crossings"]
BENEFIT = [False] * len(CRITERIA)   # every criterion is "lower is better"

# Importance levels (1-5) are the author's judgment: landslide exposure highest for a climate-resilience study,
# then grade, bends and earthwork, then structures, with length and total climb as the cost proxies. They are
# converted to Saaty pairwise ratios (rounded to the 1-9 scale), which keeps the matrix only approximately consistent
# so the consistency ratio is a real check.
LEVEL = {"length_km": 2, "mean_susceptibility": 5, "km_high_risk": 5, "km_over_8%_grade": 4,
         "rise_m": 2, "sharp_bends": 3, "earthwork_index": 3, "stream_crossings": 2}

def _saaty(x):
    x = max(1 / 9, min(9, x))
    return round(x) if x >= 1 else 1 / round(1 / x)

AHP_MATRIX = np.array([[_saaty(LEVEL[a] / LEVEL[b]) for b in CRITERIA] for a in CRITERIA], float)

def rank_alternatives(table, matrix=AHP_MATRIX):
    """table: DataFrame (alternatives x CRITERIA). Returns weights, consistency ratio, scores (Series)."""
    import pandas as pd
    w = ahp_weights(matrix)
    cr = consistency_ratio(matrix)
    s = rank(table[CRITERIA].values, w, BENEFIT)
    return w, cr, pd.Series(s, index=table.index).sort_values(ascending=False)

def sensitivity(table, w, n=2000, concentration=30, seed=0):
    """Re-rank under random weight vectors centred on the AHP weights; returns the share of draws in
    which each alternative ranks first (does the answer survive imprecise judgments?)."""
    rng = np.random.default_rng(seed)
    wins = dict.fromkeys(table.index, 0)
    for _ in range(n):
        s = rank(table[CRITERIA].values, rng.dirichlet(np.asarray(w) * concentration), BENEFIT)
        wins[table.index[int(np.argmax(s))]] += 1
    return {k: v / n for k, v in wins.items()}
