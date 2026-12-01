"""Purpose: single-file experiment loop for the tree-ensemble model (boosting + forest).
Usage: uv run autoresearch/trees.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Starting point: the refine.py winner (dev CV 175.25): histogram gradient boosting
blended with 15% Random Forest. One focused change per experiment; see
autoresearch/trees-notes.md for what was tried and why.
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from oof_cache import fold_key, load
from prepare import SEED, evaluate

HGB = dict(loss="gamma", learning_rate=0.08, max_iter=800, max_leaf_nodes=7, min_samples_leaf=10,
           l2_regularization=1.0, max_features=0.6)
RF = dict(n_estimators=240, max_depth=20, max_features=0.5, min_samples_leaf=4, n_jobs=4)
W_RF = 0.15
W_XGB = 0.3                                   # weight of xgb.py's XGBoost inside the tree blend
NIGHT_OFFSET = 10.0                           # target = spend / (NPERNOC + offset), as in train.py
W_CAT = 0.3                                   # weight of the cached CatBoost (cat.py)
W_KNN = 0.25                                  # weight of the cached two-stage KNN (train.py)
RS = SEED + int(os.environ.get("TREES_SEED", 0))   # seed offset, to measure seed noise


def fold_features(X_train, X_val):
    """PRE: raw frames share a schema. POST: categorical dtypes learned on training rows only."""
    train = X_train.drop(columns=["ANYO", "MES"])
    val = X_val.drop(columns=["ANYO", "MES"])
    categorical = train.select_dtypes(exclude="number").columns
    for column in categorical.union(["CCAA_RESIDENCIA"]):
        train[column] = train[column].astype("category")
        known = val[column].where(val[column].isin(train[column].cat.categories))
        val[column] = known.astype(train[column].dtype)
    return train, val


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features: categories learned on the training rows only.
    train, val = fold_features(X_train, X_val)

    # 2. Gradient boosting with gamma loss (log link) on the spend rate.
    hgb = HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False,
                                        random_state=RS, **HGB)
    # Target = spend per (nights + offset); weight (nights + offset)^2 puts the loss back on the euro scale.
    n_tr = train["NPERNOC"].to_numpy(float) + NIGHT_OFFSET
    n_va = val["NPERNOC"].to_numpy(float) + NIGHT_OFFSET
    p_hgb = hgb.fit(train, y_train / n_tr, sample_weight=n_tr**2).predict(val) * n_va

    # 3. Random Forest on one-hot categories.
    oh_tr = pd.get_dummies(train, dummy_na=True)
    oh_va = pd.get_dummies(val, dummy_na=True).reindex(columns=oh_tr.columns, fill_value=False)
    p_rf = RandomForestRegressor(random_state=RS, **RF).fit(oh_tr, y_train).predict(oh_va)

    # 4. XGBoost (xgb.py; imported here because xgb.py reuses fold_features from this file).
    import xgb
    p_xgb = xgb.fit_predict(X_train, y_train, X_val)

    # 5. Fixed-weight blend of trees, then with the cached out-of-fold CatBoost and KNN (slow models).
    p_trees = (1 - W_RF - W_XGB) * p_hgb + W_RF * p_rf + W_XGB * p_xgb
    key = fold_key(X_val.index)
    p_cat, p_knn = load("cat")[key], load("knn")[key]
    return np.maximum((1 - W_CAT - W_KNN) * p_trees + W_CAT * p_cat + W_KNN * p_knn, 0)


if __name__ == "__main__":
    evaluate(fit_predict)
