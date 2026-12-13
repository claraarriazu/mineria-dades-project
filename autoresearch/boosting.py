"""Purpose: compare CART with gradient-boosted trees under grouped CV.
Usage: uv run --locked autoresearch/boosting.py --trials 120
Author: Codex
Date: 2026-11-30
"""

import argparse
import csv
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler
from sklearn.tree import DecisionTreeRegressor

from prepare import SEED, evaluate

BASELINE = dict(learning_rate=0.08, max_iter=200, max_leaf_nodes=15)
SPACE = {
    "learning_rate": [0.025, 0.05, 0.08, 0.12],
    "max_iter": [150, 300, 500, 800],
    "max_leaf_nodes": [7, 15, 31, 63],
    "min_samples_leaf": [10, 20, 40, 80],
    "l2_regularization": [0.0, 1.0, 5.0, 15.0],
    "max_features": [0.6, 0.8, 1.0],
    "add_counts": [False, True],
}
XGB_BASELINE = dict(n_estimators=400, learning_rate=0.05, max_depth=5, min_child_weight=4)
XGB_SPACE = {
    "n_estimators": [250, 500, 800],
    "learning_rate": [0.03, 0.06, 0.10],
    "max_depth": [3, 5, 7, 9],
    "min_child_weight": [1, 4, 12, 24],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1.0, 5.0, 15.0],
    "add_counts": [False, True],
}


def fold_features(X_train, X_val, add_counts):
    """PRE: raw feature frames share a schema. POST: categories come from training."""
    # 1. Drop constants and optionally count yes answers per survey block.
    train = X_train.drop(columns=["ANYO", "MES"])
    val = X_val.drop(columns=["ANYO", "MES"])
    if add_counts:
        for prefix in ("GASTO_", "ACTI_", "VIAJA_"):
            columns = train.columns[train.columns.str.startswith(prefix)]
            train[f"{prefix}COUNT"] = train[columns].eq("Sí").sum(axis=1)
            val[f"{prefix}COUNT"] = val[columns].eq("Sí").sum(axis=1)

    # 2. Declare unordered categories, including integer residence codes.
    categorical = train.select_dtypes(exclude="number").columns
    for column in categorical.union(["CCAA_RESIDENCIA"]):
        train[column] = train[column].astype("category")
        known = val[column].where(val[column].isin(train[column].cat.categories))
        val[column] = known.astype(train[column].dtype)
    return train, val


def fit_predict(X_train, y_train, X_val, *, cart=False, add_counts=False, **params):
    """PRE: inputs are one fold and euro targets. POST: nonnegative euro predictions."""
    train, val = fold_features(X_train, X_val, add_counts)
    if cart:
        train = pd.get_dummies(train, dummy_na=True)
        val = pd.get_dummies(val, dummy_na=True).reindex(columns=train.columns, fill_value=False)
        model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED)
    else:
        model = HistGradientBoostingRegressor(
            categorical_features="from_dtype", early_stopping=False, random_state=SEED, **params
        )
    return np.maximum(model.fit(train, y_train).predict(val), 0)


def fit_xgboost(X_train, y_train, X_val, *, add_counts=False, **params):
    """PRE: inputs are one fold and euro targets. POST: nonnegative euro predictions."""
    from xgboost import DMatrix, XGBRegressor

    train, val = fold_features(X_train, X_val, add_counts)
    model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", enable_categorical=True,
        random_state=SEED, n_jobs=2, **params,
    )
    model.fit(train, y_train)
    if str(params.get("device", "cpu")).startswith("cuda"):
        booster = model.get_booster()
        active = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if not active.startswith("cuda"):
            raise RuntimeError(f"XGBoost requested CUDA but trained on {active}")
        return np.maximum(booster.predict(DMatrix(val, enable_categorical=True)), 0)
    return np.maximum(model.predict(val), 0)


def search(fit, configs, writer=None, stream=None):
    # 1. Keep the CART reference separate from the boosting incumbent.
    best_rmse, best_params = float("inf"), None
    for label, params in configs:
        recipe = json.dumps(params, sort_keys=True)
        print(f"trial {label} {recipe}", flush=True)
        start = time.monotonic()
        score = evaluate(partial(fit, **params))
        # 2. Record every score and retain the best boosted tree configuration.
        improved = label != "cart" and score < best_rmse
        if improved:
            best_rmse, best_params = score, params
            print(f"best_so_far: {best_rmse:.4f} {recipe}", flush=True)
        if writer is not None:
            writer.writerow([label, f"{score:.8f}", f"{time.monotonic() - start:.1f}", improved, recipe])
            stream.flush()
    print(f"best: {best_rmse:.4f} {json.dumps(best_params, sort_keys=True)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("hist", "xgboost"), default="hist")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="XGBoost training device")
    parser.add_argument("--search-seed", type=int, default=SEED, help="Randomized search seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trials", type=int, default=0, help="Randomized trials after the baselines")
    mode.add_argument("--params", type=json.loads, help="Evaluate one JSON configuration from the log")
    parser.add_argument("--results", type=Path, help="Write search results to a new TSV file")
    args = parser.parse_args()
    if args.device == "cuda" and args.engine != "xgboost":
        parser.error("--device cuda requires --engine xgboost")
    device = {"device": "cuda"} if args.device == "cuda" else {}
    if args.engine == "hist":
        fit, baseline, space = fit_predict, BASELINE, SPACE
        configs = [("cart", {"cart": True})]
    else:
        fit, baseline, space = fit_xgboost, XGB_BASELINE, XGB_SPACE
        configs = []
    if not 0 <= args.trials <= int(np.prod([len(values) for values in space.values()])):
        parser.error("--trials must be between zero and the number of unique configurations")
    if args.params is not None:
        if args.results:
            parser.error("--results is for searches")
        evaluate(partial(fit, **(device | args.params)))
        return
    configs.append(("baseline", baseline | device))
    candidates = ParameterSampler(space, n_iter=args.trials, random_state=args.search_seed)
    configs.extend((i, params | device) for i, params in enumerate(candidates, start=1))
    if not args.results:
        search(fit, configs)
    else:
        with args.results.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["trial", "val_rmse", "seconds", "new_boosting_best", "params"])
            stream.flush()
            search(fit, configs, writer, stream)


if __name__ == "__main__":
    main()
