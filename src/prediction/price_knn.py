"""Calibrate prices from cross-fitted donor forecasts of other profiles."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.config import NON_MARKET_LODGING
from src.preprocessing.data_prep import clean_frame
from src.prediction.predict import PERSON17_COLS
from src.evaluation.validation import check_predictions, make_groups


def _coordinates(trips, prices):
    df = clean_frame(trips)
    flags = np.column_stack([
        ~trips["ALOJAPRIN"].isin(NON_MARKET_LODGING),
        df["TRANSPRIN"].eq("Transporte aéreo"),
        df["ALOJAPRIN"].str.startswith("Hotel"),
        df["PAQUETE"].eq("Sí"),
        df["MOTIV"].str.startswith("Visitas"),
        df["ALOJAPRIN"].str.startswith("Vivienda completa"),
    ]).astype(float)
    return np.column_stack([2 * np.log(prices), 0.5 * flags])


def _error_scale(prices):
    return 100 * (np.clip(prices, 60., 5000.) / 500) ** 0.7


def _calibrate(train, spending, oof, trips, prices):
    """Use positive, cross-fitted donor forecasts only. Return one calibrated price per query trip."""
    oof = check_predictions(oof, len(train))
    prices = check_predictions(prices, len(trips))
    spending = np.asarray(spending, dtype=float)
    if spending.shape != oof.shape or not np.isfinite(spending).all() or (spending < 0).any():
        raise ValueError("Invalid or misaligned donor spending")
    if min(len(train), len(trips)) == 0 or np.any(oof <= 0) or np.any(prices <= 0):
        raise ValueError("Calibration requires nonempty, strictly positive prices")

    # Build group labels jointly so equal profiles get the same label in both sets.
    profiles = pd.concat([train[PERSON17_COLS], trips[PERSON17_COLS]], ignore_index=True)
    keys = make_groups(profiles)
    train_keys, query_keys = keys[:len(train)], keys[len(train):]
    donors, queries = _coordinates(train, oof), _coordinates(trips, prices)
    residual = np.clip((spending - oof) / _error_scale(oof), -2.5, 2.5)
    k = min(128, len(train))
    correction = np.zeros(len(trips))
    for start in range(0, len(trips), 256):
        block = slice(start, start + 256)
        dist = cdist(queries[block], donors, metric="sqeuclidean")
        dist[query_keys[block, None] == train_keys] = np.inf
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        weight = np.exp(-np.take_along_axis(dist, idx, axis=1) / (2 * 0.25 ** 2))
        # One unit of weight at zero shrinks isolated trips toward the original price.
        correction[block] = (weight * residual[idx]).sum(axis=1) / (1 + weight.sum(axis=1))
    return check_predictions(np.maximum(14., prices + 0.5 * _error_scale(prices) * correction), len(trips))
