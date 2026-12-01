"""Purpose: standalone CatBoost model for GASTOFI_TOTAL, scored with the fixed grouped CV.
Usage: uv run --with catboost autoresearch/cat.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Same target as trees.py / xgb.py (spend rate, weight (nights + offset)^2). CatBoost has no
gamma loss, so Tweedie with variance power close to 2 plays that role. Categories use
CatBoost's ordered target statistics, which are computed inside each training fold.
"""

import os

import numpy as np
from catboost import CatBoostRegressor

from prepare import SEED, evaluate
from trees import fold_features

CAT = dict(loss_function="Tweedie:variance_power=1.9", iterations=1500, learning_rate=0.05,
           depth=6, l2_leaf_reg=3.0)
NIGHT_OFFSET = 10.0                                  # target = spend / (NPERNOC + offset)
RS = SEED + int(os.environ.get("TREES_SEED", 0))     # seed offset, to measure seed noise


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features; CatBoost wants categories as strings with an explicit missing level.
    train, val = fold_features(X_train, X_val)
    cats = list(train.select_dtypes("category").columns)
    for frame in (train, val):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)

    # 2. Target = spend per (nights + offset); weight (nights + offset)^2 puts the loss on the euro scale.
    n_tr = train["NPERNOC"].to_numpy(float) + NIGHT_OFFSET
    n_va = val["NPERNOC"].to_numpy(float) + NIGHT_OFFSET

    # 3. Boosted oblivious trees with ordered target statistics for the categories.
    model = CatBoostRegressor(random_seed=RS, thread_count=4, verbose=0, allow_writing_files=False, **CAT)
    model.fit(train, y_train / n_tr, sample_weight=n_tr**2, cat_features=cats)
    return np.maximum(model.predict(val) * n_va, 0)


if __name__ == "__main__":
    evaluate(fit_predict)
