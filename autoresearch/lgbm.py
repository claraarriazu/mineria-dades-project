"""Purpose: standalone LightGBM model for GASTOFI_TOTAL, the duration-scaled baseline for the cost-corrected member.
Usage: uv run --extra xgboost --with lightgbm autoresearch/lgbm.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Same target and features as the HGB/XGBoost members (spend / night_scale, weight night_scale^2,
booster_features). LightGBM grows trees leaf-wise and bins categories its own way, so its errors
should differ from the other boosters'. Settings are untuned defaults close to xgb.py; it replaced HGB in the blend.
"""

import os

import numpy as np
from lightgbm import LGBMRegressor

from prepare import SEED, evaluate
from trees import booster_features, night_scale

LGB = dict(objective="tweedie", tweedie_variance_power=1.5, n_estimators=1000, learning_rate=0.03, num_leaves=15,
           min_child_samples=20, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, verbose=-1)
RS = SEED + int(os.environ.get("TREES_SEED", 0))


def fit_predict(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: nonnegative euro predictions."""
    # 1. Fold-level features: categories learned on the training rows only.
    train, val = booster_features(X_train, X_val)

    # 2. Target = spend / night_scale; weight night_scale^2 puts the loss on the euro scale.
    s_tr, s_va = night_scale(train), night_scale(val)
    model = LGBMRegressor(random_state=RS, **LGB).fit(train, y_train / s_tr, sample_weight=s_tr**2)
    return np.maximum(model.predict(val) * s_va, 0)


if __name__ == "__main__":
    evaluate(fit_predict)
