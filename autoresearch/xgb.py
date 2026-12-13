"""Purpose: standalone XGBoost model for GASTOFI_TOTAL, scored with the fixed grouped CV.
Usage: uv run --extra xgboost autoresearch/xgb.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Starting point: the best CUDA sweep configuration (dev 178.77, squared loss on euros),
moved to the spend-rate target with gamma loss that won in trees.py.
"""

import os

import numpy as np
from xgboost import XGBRegressor

from prepare import SEED, evaluate
from trees import booster_features, night_scale

XGB = dict(objective="reg:tweedie", tweedie_variance_power=1.7, n_estimators=1600, learning_rate=0.015,
           max_depth=4,
           min_child_weight=12, reg_lambda=5.0, subsample=0.7, colsample_bytree=0.6)
RS = SEED + int(os.environ.get("TREES_SEED", 0))     # seed offset, to measure seed noise
N_BAG = 3                                            # fits with different seeds, averaged (less variance)


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features: categories learned on the training rows only.
    train, val = booster_features(X_train, X_val)

    # 2. Target = spend / night_scale (trees.py); weight night_scale^2 puts the loss on the euro scale.
    n_tr, n_va = night_scale(train), night_scale(val)

    # 3. Boosted trees on the GPU with native categorical splits.
    preds = []
    for b in range(N_BAG):
        model = XGBRegressor(tree_method="hist", enable_categorical=True, device="cuda",
                             random_state=RS + 100 * b, **XGB)
        model.fit(train, y_train / n_tr, sample_weight=n_tr**2)
        model.set_params(device="cpu")               # predict on CPU: pandas input, no transfer warning
        preds.append(model.predict(val))
    return np.maximum(np.mean(preds, axis=0) * n_va, 0)


if __name__ == "__main__":
    evaluate(fit_predict)
