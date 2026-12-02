"""Purpose: single-file experiment loop for the tree-ensemble model (LightGBM + XGBoost + 2 CatBoosts).
Usage: uv run --extra xgboost --with catboost --with lightgbm autoresearch/trees.py   (prints val_rmse from prepare.evaluate)
Author: Claude
Date: 2026-12-01

Starting point: the refine.py winner (dev CV 175.25): histogram gradient boosting
blended with 15% Random Forest. One focused change per experiment; see the
2026-12-01 sections of autoresearch/NOTES.md for what was tried and why.
"""

import os

import numpy as np
import pandas as pd

from geo import dist_km
from oof_cache import fold_key, load
from prepare import SEED, evaluate

NIGHT_OFFSET, NIGHT_POWER = 5.0, 0.5          # target = spend / sqrt(NPERNOC + 5): per-night cost falls on long trips
CACHED = ["cat", "cat_rmse"]                  # CatBoost Tweedie and squared loss (cat.py), slow: cached OOF
STRETCH = 1.02   # the plain average is shrunk to the mean: OOF slope of y on it is 1.025 (seed 0) / 1.024 (seed 1)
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
    train = X_train.drop(columns=["ANYO", "MES"]).assign(LODGING_REGIME=lodging_regime(X_train), DIST_KM=dist_km(X_train))
    val = X_val.drop(columns=["ANYO", "MES"]).assign(LODGING_REGIME=lodging_regime(X_val), DIST_KM=dist_km(X_val))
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
    """fold_features + TRIP_REGIME, for the LightGBM and XGBoost members only. CatBoost builds category combinations
    itself and got worse with it (Tweedie 166.50 -> 168.20); HGB/XGB gained on long-haul trips."""
    train, val = fold_features(X_train, X_val)
    train["TRIP_REGIME"] = trip_regime(X_train).astype("category")
    known = trip_regime(X_val).where(lambda s: s.isin(train["TRIP_REGIME"].cat.categories))
    val["TRIP_REGIME"] = known.astype(train["TRIP_REGIME"].dtype)
    return train, val


def fit_predict(X_train, y_train, X_val):
    """CV entry point: fitted LightGBM + XGBoost, plus the cached out-of-fold CatBoosts for this fold."""
    cached = [load(name)[fold_key(X_val.index)] for name in CACHED]
    return blend(fit_members(X_train, y_train, X_val) + cached)


def blend(members):
    """Plain average of all members (fitted weights were unstable across repeats), stretched by STRETCH:
    averaging regularized models pulls expensive trips toward the mean (top decile under-predicted by ~54 EUR)."""
    return np.maximum(STRETCH * np.mean(members, axis=0), 0)


def fit_members(X_train, y_train, X_val):
    """PRE: one fold of raw rows and euro targets. POST: [LightGBM, XGBoost] euro predictions for X_val.
    Both use booster_features and the spend / night_scale target (lgbm.py, xgb.py). LightGBM replaced
    HistGradientBoosting on 2026-12-01 (blend pooled -1.05 seed 0, -0.72 seed 1, all repeats better)."""
    import lgbm   # imported here: lgbm.py and xgb.py reuse booster_features from this file
    import xgb
    return [lgbm.fit_predict(X_train, y_train, X_val), xgb.fit_predict(X_train, y_train, X_val)]


if __name__ == "__main__":
    evaluate(fit_predict)
