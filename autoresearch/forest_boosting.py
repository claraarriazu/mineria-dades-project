"""Purpose: compare Random Forest and its blends with boosted trees.
Usage: uv run --locked autoresearch/forest_boosting.py --help
Author: Codex
Date: 2026-11-30
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterSampler

from boosting import fit_predict, fold_features
from prepare import N_REPEATS, SEED, _check, _folds, _split, rmse

WEIGHTS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
FOREST = dict(n_estimators=160, n_jobs=2, random_state=SEED)
BASELINE = dict(max_features=0.5, min_samples_leaf=2)
SPACE = {
    "max_depth": [12, 20, None],
    "max_features": [0.25, 0.5, 0.75, 1.0],
    "max_samples": [0.7, 0.9, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "add_counts": [False, True],
}


def load_boosting(path):
    """PRE: TSV from boosting.py with a completed boosted fit. POST: best boosting parameters."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream, delimiter="\t") if row["trial"] != "cart"]
    return json.loads(min(rows, key=lambda row: float(row["val_rmse"]))["params"])


def prepare_folds(boosting):
    """PRE: boosting parameters are fixed. POST: inputs and predictions for the dev folds."""
    # 1. Reuse the fixed group assignment and reserve the lockbox.
    X, y, groups, is_lock = _split()
    dev, target, dev_groups = X.loc[~is_lock], y[~is_lock], groups[~is_lock]
    for repeat in range(N_REPEATS):
        for tr, va in _folds(dev_groups, repeat):
            # 2. Fit boosting once per fold and prepare both forest feature sets.
            raw_train, raw_val = dev.iloc[tr], dev.iloc[va]
            boosted = _check(fit_predict(raw_train, target[tr], raw_val, **boosting), len(va))
            encoded = {}
            for add_counts in (False, True):
                train, val = fold_features(raw_train, raw_val, add_counts)
                encoded[add_counts] = (pd.get_dummies(train, dummy_na=True),
                                       pd.get_dummies(val, dummy_na=True))
            yield encoded, target[tr], target[va], boosted


def score_forest(folds, *, weights=WEIGHTS, add_counts=False, **params):
    scores = []
    for encoded, y_train, y_val, boosted in folds:
        train, val = encoded[add_counts]
        forest = RandomForestRegressor(**(FOREST | params))
        prediction = _check(forest.fit(train, y_train).predict(val), len(y_val))
        scores.append([rmse(y_val, boosted + weight * (prediction - boosted)) for weight in weights])
    return np.asarray(scores)


def search(folds, boosting, trials, stream):
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow(["trial", "forest_weight", "val_rmse", "val_rmse_std", "forest", "boosting"])
    boosting_json = json.dumps(boosting, sort_keys=True)
    scores = [rmse(y_val, boosted) for _, _, y_val, boosted in folds]
    best = float(np.mean(scores))
    writer.writerow(["boosting", 0.0, f"{best:.8f}", f"{np.std(scores, ddof=1):.8f}", "{}", boosting_json])
    stream.flush()
    print(f"boosting_only: {best:.4f} {boosting_json}", flush=True)

    candidates = ParameterSampler(SPACE, n_iter=trials, random_state=SEED)
    for trial, params in enumerate([BASELINE, *candidates]):
        recipe = json.dumps(params, sort_keys=True)
        print(f"forest_trial {trial} {recipe}", flush=True)
        scores = score_forest(folds, **params)
        means, stds = scores.mean(axis=0), scores.std(axis=0, ddof=1)
        for weight, mean, std in zip(WEIGHTS, means, stds):
            writer.writerow([trial, weight, f"{mean:.8f}", f"{std:.8f}", recipe, boosting_json])
            if mean < best:
                best = mean
                print(f"best_so_far: {best:.4f} forest_weight={weight} {recipe}", flush=True)
        stream.flush()
        i = means.argmin()
        print(f"forest_only: {means[-1]:.4f} trial_best: {means[i]:.4f} forest_weight={WEIGHTS[i]}")
    print(f"best: {best:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boosting-results", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    if not 0 <= args.trials <= int(np.prod([len(values) for values in SPACE.values()])):
        parser.error("--trials must be between zero and the number of unique configurations")
    boosting = load_boosting(args.boosting_results)
    print(f"preparing grouped folds for {boosting}", flush=True)
    with args.results.open("x", encoding="utf-8", newline="") as stream:
        search(list(prepare_folds(boosting)), boosting, args.trials, stream)


if __name__ == "__main__":
    main()
