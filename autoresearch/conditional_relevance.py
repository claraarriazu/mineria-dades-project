"""Measure validation RMSE after shuffling features among trips with similar observable characteristics.
Usage: uv run --extra xgboost --with lightgbm --with catboost autoresearch/conditional_relevance.py
Author: Codex
Date: 2026-12-02
"""

import numpy as np
import pandas as pd

import feature_relevance as relevance
import prepare
import trees


def comparisons(trips):
    market = trips.ALOJAPRIN.isin(trees.NON_MARKET)
    duration = pd.cut(trips.NPERNOC, [0, 3, 7, 14, np.inf])
    abroad = trips.PAISDEST.ne("España")
    yield "Nights", ["NPERNOC"], [trips.PAISDEST, market]
    yield "Accommodation type", ["ALOJAPRIN"], [trips.PAISDEST, market, duration]
    yield "Destination region", ["PAISDEST"], [abroad, trips.TRANSPRIN, market, duration]
    yield "Transport booking", ["RESERV_TRANSP"], [trips.PAISDEST, trips.TRANSPRIN, trips.RESERV_TRANSP.isna()]
    for label, prefix in [("Activities", "ACTI_"), ("Travel companions", "VIAJA_")]:
        cols = trips.filter(regex="^" + prefix).columns
        yield label, cols, [trips.PAISDEST, market, duration, trips[cols].isna().all(axis=1)]


def measure(models, train, validation, target, groups, baseline, fold):
    """Return original and shuffled squared errors per repeat and validation group."""
    np.testing.assert_allclose(relevance.predict(models, train, validation), baseline, rtol=1e-6, atol=1e-5)
    validation = validation.reset_index(drop=True)
    records = []
    for label, columns, strata in comparisons(validation):
        cells = validation.groupby(strata, observed=True, dropna=False).indices.values()
        rng = np.random.default_rng(prepare.SEED + fold)
        errors = {"baseline": (baseline - target)**2}
        moved = []
        for shuffle in range(5):
            order = np.arange(len(validation))
            for cell in cells:
                order[cell] = rng.permutation(cell)
            changed = validation.copy()
            changed[columns] = validation[columns].iloc[order].reset_index(drop=True)
            same = changed[columns].eq(validation[columns]).fillna(False) | (changed[columns].isna() & validation[columns].isna())
            moved.append(1 - same.all(axis=1).mean())
            prediction = relevance.predict(models, train, changed)
            errors[f"shuffle_{shuffle}"] = (prediction - target)**2
        by_group = pd.DataFrame(errors).assign(group=groups, n=1).groupby("group").sum()
        records.append((label, fold, np.mean(moved), by_group))
    return records


def summarise(records):
    """Bootstrap distinct validation groups within folds, retaining all five shuffles on each draw."""
    rows = []
    for label in dict.fromkeys(r[0] for r in records):
        draws, observed, moved = [], [], []
        for name, fold, fraction, block in records:
            if name != label:
                continue
            rng = np.random.default_rng(prepare.SEED + fold)
            totals = block.to_numpy()
            samples = [totals.sum(axis=0)]
            for _ in range(1000):
                samples.append(totals[rng.integers(len(block), size=len(block))].sum(axis=0))
            samples = np.asarray(samples)
            rmse = np.sqrt(samples[:, :-1] / samples[:, -1:])
            delta = rmse[:, 1:].mean(axis=1) - rmse[:, 0]
            observed.append(delta[0])
            draws.append(delta[1:])
            moved.append(fraction)
        low, high = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
        rows.append((label, np.mean(observed), low, high, np.mean(moved), *observed))
    return pd.DataFrame(rows, columns=["feature", "delta_eur", "low", "high", "fraction_changed", "fold_2", "fold_3", "fold_4"])


def main():
    trips, target, groups, locked = prepare._split()
    trips, target, groups = trips[~locked].reset_index(drop=True), target[~locked], groups[~locked]
    records = []
    for fold, (tr, va) in enumerate(prepare._folds(groups, 100)):
        if fold < 2:
            continue
        models, members = relevance.fit_reference(trips.iloc[tr], target[tr], trips.iloc[va])
        models, members[0] = relevance.correct_lightgbm(models, trips.iloc[tr], target[tr], trips.iloc[va])
        records.extend(measure(models, trips.iloc[tr], trips.iloc[va], target[va], groups[va], trees.blend(members), fold))
    print(summarise(records).to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
