"""Landslide susceptibility: Random Forest (primary) vs XGBoost (comparison)."""
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

def evaluate(X, y):
    """5-fold CV AUC for both models. Small inventories: trust CV, not one split."""
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = {"rf": RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=42),
              "xgb": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="auc")}
    return {k: cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean() for k, m in models.items()}

def fit(X, y, kind="rf", path="models/lsm.pkl"):
    m = (RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=42)
         if kind == "rf" else XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=42)
    m.fit(Xtr, ytr)
    print(f"{kind} holdout AUC: {roc_auc_score(yte, m.predict_proba(Xte)[:, 1]):.3f}")
    m.fit(X, y); joblib.dump(m, path)
    return m

def predict_raster(model, stack):
    n, h, w = stack.shape
    X = np.nan_to_num(stack.reshape(n, -1).T)
    return model.predict_proba(X)[:, 1].reshape(h, w).astype("float32")


def spatial_cv(X, y, xy, block_m=3000, seed=42):
    """Block cross-validation: nearby points never sit in both train and test (honest AUC)."""
    from sklearn.model_selection import GroupKFold
    xy = np.asarray(xy)
    groups = (xy[:, 0] // block_m).astype(int) * 100000 + (xy[:, 1] // block_m).astype(int)
    out = {}
    for name, mk in {"rf": lambda: RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed),
                     "xgb": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="auc")}.items():
        aucs = []
        for tr, te in GroupKFold(5).split(X, y, groups):
            if len(set(y[te])) < 2: continue
            m = mk().fit(X[tr], y[tr]); aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        out[name] = float(np.mean(aucs))
    return out
