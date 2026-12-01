"""Purpose: single-file experiment loop for the tree-ensemble model (boosting + forest).
Usage: uv run autoresearch/trees.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Starting point: the refine.py winner (dev CV 175.25): histogram gradient boosting
blended with 15% Random Forest. One focused change per experiment; see
autoresearch/trees-notes.md for what was tried and why.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from boosting import fold_features
from prepare import SEED, evaluate

HGB = dict(learning_rate=0.08, max_iter=800, max_leaf_nodes=7, min_samples_leaf=10,
           l2_regularization=1.0, max_features=0.6)
RF = dict(n_estimators=240, max_depth=20, max_features=0.5, min_samples_leaf=4, n_jobs=4)
W_RF = 0.15


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features: categories learned on the training rows only.
    train, val = fold_features(X_train, X_val, add_counts=False)

    # 2. Gradient boosting on the raw euro target (squared loss = the metric).
    hgb = HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False,
                                        random_state=SEED, **HGB)
    p_hgb = hgb.fit(train, y_train).predict(val)

    # 3. Random Forest on one-hot categories.
    oh_tr = pd.get_dummies(train, dummy_na=True)
    oh_va = pd.get_dummies(val, dummy_na=True).reindex(columns=oh_tr.columns, fill_value=False)
    p_rf = RandomForestRegressor(random_state=SEED, **RF).fit(oh_tr, y_train).predict(oh_va)

    # 4. Fixed-weight blend.
    return np.maximum((1 - W_RF) * p_hgb + W_RF * p_rf, 0)


if __name__ == "__main__":
    evaluate(fit_predict)
