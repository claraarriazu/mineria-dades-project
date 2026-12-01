"""Purpose: two-part ("mixture of experts") model for GASTOFI_TOTAL, aimed at the expensive trips.
Usage: uv run --extra xgboost --with catboost autoresearch/twopart.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Law of total expectation, with T = 90th percentile of the training-fold spend:
    E[y|x] = P(y>T|x) * E[y|x, y>T] + (1 - P(y>T|x)) * E[y|x, y<=T]
1. a classifier estimates P(y>T|x) (the trees already rank expensive trips with AUC 0.99);
2. one regressor is fitted only on expensive trips, one only on the others;
3. the prediction mixes them with the classifier's probability.
The expensive-trip regressor no longer compromises with the 90% of cheap trips.
"""

import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from prepare import SEED, evaluate
from trees import booster_features, night_scale

HGB = dict(loss="gamma", learning_rate=0.08, max_iter=800, max_leaf_nodes=7, min_samples_leaf=10,
           l2_regularization=1.0, max_features=0.6)   # the HGB member trees.py used until 2026-12-01
Q_EXPENSIVE = 0.90                                   # T = this quantile of the training-fold spend
CLF = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=1.0)
RS = SEED + int(os.environ.get("TREES_SEED", 0))


def expert(train, y, mask, val):
    """PRE: mask selects the expert's training rows. POST: its euro predictions for every val row.
    Same recipe as trees.py's former HGB member: gamma loss on spend / night_scale, weight night_scale^2."""
    s_tr, s_va = night_scale(train), night_scale(val)
    model = HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False,
                                          random_state=RS, **HGB)
    model.fit(train[mask], y[mask] / s_tr[mask], sample_weight=s_tr[mask] ** 2)
    return model.predict(val) * s_va


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features (categories learned on training rows only) and the expensive threshold.
    train, val = booster_features(X_train, X_val)
    big = y_train > np.quantile(y_train, Q_EXPENSIVE)

    # 2. P(expensive | x).
    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", early_stopping=False,
                                         random_state=RS, **CLF)
    p = clf.fit(train, big).predict_proba(val)[:, 1]

    # 3. One expert per regime, mixed by the probability.
    return np.maximum(p * expert(train, y_train, big, val) + (1 - p) * expert(train, y_train, ~big, val), 0)


if __name__ == "__main__":
    evaluate(fit_predict)
