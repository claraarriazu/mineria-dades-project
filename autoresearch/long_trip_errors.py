"""Inspect long trips outside Europe using the December 2 cost blend's out-of-fold predictions.
Usage: uv run --locked autoresearch/long_trip_errors.py
Author: Codex
Date: 2026-12-02
"""

import hashlib

import numpy as np
import pandas as pd

import prepare
from oof_cache import fold_key
from trees import NON_MARKET

BASELINE = "ef20f1d"
PROCESSED = prepare.ROOT / "data" / "processed"


def load_predictions(groups, trip_count, revision):
    """Read the frozen dev archive after checking the training file, model and fold layout."""
    path = PROCESSED / f"cost_blend_{revision}_seed0_oof.npz"
    digest = hashlib.sha256((prepare.DATA_DIR / "train.csv").read_bytes()).hexdigest()
    predictions = np.full((prepare.N_REPEATS, trip_count), np.nan)
    with np.load(path) as cache:
        if str(cache["__train_sha256__"]) != digest or not str(cache["__model_commit__"]).startswith(revision):
            raise ValueError(f"Unexpected data or model in {path}")
        for repeat in range(prepare.N_REPEATS):
            for _, validation in prepare._folds(groups, repeat):
                predictions[repeat, validation] = prepare._check(cache[fold_key(validation)], len(validation))
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete development predictions")
    return predictions


def scenario_support(trips, groups):
    """Count training trips of any duration with the same four survey attributes for each validation trip."""
    scenario = pd.Series(list(zip(trips.PAISDEST, trips.TRANSPRIN, trips.ALOJAPRIN.isin(NON_MARKET),
                                  trips.PAQUETE.fillna("Missing"), strict=True)))
    support = np.zeros(len(trips))
    for repeat in range(prepare.N_REPEATS):
        for train, validation in prepare._folds(groups, repeat):
            counts = scenario.iloc[train].value_counts()
            support[validation] += scenario.iloc[validation].map(counts).fillna(0) / prepare.N_REPEATS
    return support


def main():
    trips, euros, groups, locked = prepare._split()
    ids = pd.read_csv(prepare.DATA_DIR / "train.csv", usecols=[prepare.ID_COL]).loc[~locked, prepare.ID_COL]
    trips, euros, groups = trips[~locked].reset_index(drop=True), euros[~locked], groups[~locked]
    preds = load_predictions(groups, len(trips), BASELINE)
    errors = preds - euros
    mse = np.mean(errors**2, axis=0)
    cohort = trips.PAISDEST.isin(["África", "América", "Resto del mundo"]) & trips.NPERNOC.gt(14)
    if cohort.sum() != 71 or len(np.unique(groups[cohort])) != 71:
        raise ValueError("Unexpected size or composition of the December 2 cohort")

    # Retain row-level evidence in the ignored processed-data directory for local inspection.
    review = trips.assign(ID=ids.to_numpy(), observed_eur=euros, predicted_eur=preds.mean(0),
                          error_eur=errors.mean(0), squared_error_eur2=mse,
                          cohort_error_pct=100 * mse / mse[cohort].sum(),
                          training_scenario_count=scenario_support(trips, groups))
    comparison = load_predictions(groups, len(trips), "ab13a71")
    review["updated_predicted_eur"] = comparison.mean(0)
    review["updated_error_eur"] = comparison.mean(0) - euros
    review["updated_squared_error_eur2"] = np.mean((comparison - euros)**2, axis=0)
    for repeat, prediction in enumerate(preds):
        review[f"prediction_repeat_{repeat}_eur"] = prediction
    review = review.loc[cohort].sort_values("squared_error_eur2", ascending=False)
    out = PROCESSED / f"long_trips_{BASELINE}_review.csv"
    review.to_csv(out, index=False)
    for name, mask in [("Long outside Europe", cohort), ("Other development trips", ~cohort)]:
        rmse = np.sqrt(mse[mask].mean())
        print(f"{name}: n={mask.sum()}, RMSE={rmse:.2f}, bias={errors[:, mask].mean():.2f}, "
              f"RMSE / RMS observed spend={rmse / np.sqrt(np.mean(euros[mask]**2)):.2%}")
    print(f"Ten largest errors: {review.cohort_error_pct.head(10).sum():.1f}% of cohort squared error")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
