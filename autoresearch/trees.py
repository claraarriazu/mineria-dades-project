"""Purpose: single-file experiment loop for the tree-ensemble model (HGB + XGBoost + 2 CatBoosts).
Usage: uv run autoresearch/trees.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Starting point: the refine.py winner (dev CV 175.25): histogram gradient boosting
blended with 15% Random Forest. One focused change per experiment; see the
2026-12-01 sections of autoresearch/NOTES.md for what was tried and why.
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from oof_cache import fold_key, load
from prepare import SEED, evaluate

HGB = dict(loss="gamma", learning_rate=0.08, max_iter=800, max_leaf_nodes=7, min_samples_leaf=10,
           l2_regularization=1.0, max_features=0.6)
NIGHT_OFFSET, NIGHT_POWER = 5.0, 0.5          # target = spend / sqrt(NPERNOC + 5): per-night cost falls on long trips
CACHED = ["cat", "cat_rmse"]                  # CatBoost Tweedie and squared loss (cat.py), slow: cached OOF
RS = SEED + int(os.environ.get("TREES_SEED", 0))   # seed offset, to measure seed noise


def night_scale(X):
    """Duration scale s(n) = (n + offset)^power: models predict spend / s and multiply back by s.
    Weight s^2 keeps their loss on the squared-euro scale of the metric."""
    return (X["NPERNOC"].to_numpy(float) + NIGHT_OFFSET) ** NIGHT_POWER


NON_MARKET = {"Viviendas de familiares, amigos o empresa cedidas gratuitamente", "Vivienda en propiedad",
              "Otros alojamientos no de mercado", "Viviendas de uso compartido (multipropiedad)",
              "Viviendas intercambiadas"}   # INE: lodging not bought on the market


def lodging_regime(X):
    """Market/non-market lodging x lodging-spend answer x lodging-in-package answer, as one category.
    Flags trips whose lodging type and lodging spend disagree (e.g. a hotel with no lodging spend)."""
    market = np.where(X["ALOJAPRIN"].isin(NON_MARKET), "nonmarket", "market")
    return pd.Series(market, index=X.index) + "|" + X["GASTO_ALOJA"].fillna("NA") + "|" + X["PAQ_ALOJA"].fillna("NA")


def fold_features(X_train, X_val):
    """PRE: raw frames share a schema. POST: categorical dtypes learned on training rows only."""
    train = X_train.drop(columns=["ANYO", "MES"]).assign(LODGING_REGIME=lodging_regime(X_train))
    val = X_val.drop(columns=["ANYO", "MES"]).assign(LODGING_REGIME=lodging_regime(X_val))
    categorical = train.select_dtypes(exclude="number").columns
    for column in categorical.union(["CCAA_RESIDENCIA"]):
        train[column] = train[column].astype("category")
        known = val[column].where(val[column].isin(train[column].cat.categories))
        val[column] = known.astype(train[column].dtype)
    return train, val


def trip_regime(X):
    """Destination region x main transport x package: separates long-haul flights and package tours."""
    return X["PAISDEST"].fillna("NA") + "|" + X["TRANSPRIN"].fillna("NA") + "|" + X["PAQUETE"].fillna("NA")


def booster_features(X_train, X_val):
    """fold_features + TRIP_REGIME, for HGB and XGBoost only. CatBoost builds category combinations
    itself and got worse with it (Tweedie 166.50 -> 168.20); HGB/XGB gain on long-haul trips."""
    train, val = fold_features(X_train, X_val)
    train["TRIP_REGIME"] = trip_regime(X_train).astype("category")
    known = trip_regime(X_val).where(lambda s: s.isin(train["TRIP_REGIME"].cat.categories))
    val["TRIP_REGIME"] = known.astype(train["TRIP_REGIME"].dtype)
    return train, val


def fit_predict(X_train, y_train, X_val):
    """CV entry point: fitted HGB + XGBoost, plus the cached out-of-fold CatBoosts for this fold."""
    cached = [load(name)[fold_key(X_val.index)] for name in CACHED]
    return blend(fit_members(X_train, y_train, X_val) + cached)


def blend(members):
    """Plain average of all members: no tuned weights (fitted weights were unstable across repeats)."""
    return np.maximum(np.mean(members, axis=0), 0)


def fit_members(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: [HGB, XGBoost] euro predictions for X_val."""
    # 1. Fold-level features (+ TRIP_REGIME): categories learned on the training rows only.
    train, val = booster_features(X_train, X_val)

    # 2. Gradient boosting with gamma loss (log link) on the spend rate.
    hgb = HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False,
                                        random_state=RS, **HGB)
    # Target = spend / night_scale; weight night_scale^2 puts the loss back on the euro scale.
    n_tr, n_va = night_scale(train), night_scale(val)
    p_hgb = hgb.fit(train, y_train / n_tr, sample_weight=n_tr**2).predict(val) * n_va

    # 3. XGBoost (xgb.py; imported here because xgb.py reuses fold_features from this file).
    import xgb
    return [p_hgb, xgb.fit_predict(X_train, y_train, X_val)]


if __name__ == "__main__":
    evaluate(fit_predict)
