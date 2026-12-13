"""Measure held-out permutation importance for the current model or the December 2 distance baseline.
Usage: uv run --extra xgboost --with lightgbm --with catboost autoresearch/feature_relevance.py OUTPUT.csv
Author: Codex
Date: 2026-12-02
"""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import cat
import cost_offset
import lgbm
import prepare
import trees
import xgb


def fit_reference(train, target, validation):
    """Fit the incumbent via its normal entry points and retain its estimators for repeated prediction."""
    def capture(constructor, fitted):
        def build(*args, **kwargs):
            model = constructor(*args, **kwargs)
            fitted.append(model)
            return model
        return build

    boosters, xgbs, cats = [], [], []
    with ExitStack() as stack:
        for module, name, fitted in [(lgbm, "LGBMRegressor", boosters), (xgb, "XGBRegressor", xgbs),
                                     (cat, "CatBoostRegressor", cats)]:
            stack.enter_context(patch.object(module, name, capture(getattr(module, name), fitted)))
        members = [lgbm.fit_predict(train, target, validation), xgb.fit_predict(train, target, validation)]
        for loss in ["Tweedie:variance_power=1.5", "RMSE"]:
            with patch.dict(cat.CAT, loss_function=loss):
                members.append(cat.fit_predict(train, target, validation))
    return (boosters[0], xgbs, cats, trees.night_scale), members


def correct_lightgbm(models, train, target, validation):
    """Replace the original LightGBM with the fitted cost correction and its euro multiplier."""
    train_features, val_features = trees.booster_features(train, validation)
    model, prior = cost_offset.fit_correction(train, target, train_features)
    scale = partial(cost_offset.predict_cost, prior)
    return (model, models[1], models[2], scale), scale(validation) * model.predict(val_features)


def predict(models, train, validation):
    """Return euro predictions for raw rows, recomputing distance, trip regimes and duration scaling."""
    _, features = trees.booster_features(train, validation)
    return predict_features(models, features, trees.night_scale(validation), models[3](validation))


def predict_features(models, features, scale, first_scale):
    booster, xgbs, cats, _ = models
    first = np.maximum(booster.predict(features) * first_scale, 0)
    members = [np.mean([model.predict(features) for model in xgbs], axis=0)]
    cat_features = features.drop(columns="TRIP_REGIME")
    for col in cat_features.select_dtypes("category"):
        cat_features[col] = cat_features[col].astype(object).fillna("NA").astype(str)
    members.extend(model.predict(cat_features, thread_count=2) for model in cats)
    return trees.blend([first] + [np.maximum(p * scale, 0) for p in members])


def feature_sets(columns):
    for col in columns:
        yield "feature", col, [col]
    blocks = {
        "Destination and residence": ["PAISDEST", "PROVDEST", "CCAADEST", "DESTESP", "CCAA_RESIDENCIA"],
        "Lodging": ["ALOJAPRIN", "NESTR_PPAL", "GASTO_ALOJA", "PAQ_ALOJA", "RESERV_ALOJA", "ANT_ALOJA"],
        "Transport": ["TRANSPRIN", "LOW_COST", "AVE", "GASTO_TRANS", "PAQ_TRANSP", "ANT_TRANSP", "RESERV_TRANSP"],
        "Package": [col for col in columns if "PAQ" in col],
        "Spending flags": [col for col in columns if col.startswith("GASTO_")],
        "Activities": [col for col in columns if col.startswith("ACTI_")],
        "Travel companions": [col for col in columns if col.startswith("VIAJA_")],
    }
    for name, cols in blocks.items():
        yield "block", name, cols


def measure(models, train, validation, target, baseline, fold, shuffles):
    """Return held-out RMSE increases for each raw feature and each jointly shuffled block."""
    np.testing.assert_allclose(predict(models, train, validation), baseline, rtol=1e-6, atol=1e-5)
    domestic = validation["PAISDEST"].eq("España").to_numpy()
    long_abroad = (~validation["PAISDEST"].isin(["España", "Resto de Europa"]) & validation["NPERNOC"].gt(14)).to_numpy()
    segments = [np.ones(len(target), dtype=bool), domestic, long_abroad]
    references = [prepare.rmse(target[i], baseline[i]) for i in segments]
    rng = np.random.default_rng(prepare.SEED + fold)
    sets = list(feature_sets(validation.columns))
    _, original = trees.booster_features(train, validation)
    scale = trees.night_scale(validation)
    first_scale = models[3](validation)

    def changes(kind, name, shuffle, pred):
        deltas = [prepare.rmse(target[i], pred[i]) - ref for i, ref in zip(segments, references, strict=True)]
        return kind, name, fold, shuffle, *deltas

    for shuffle in range(shuffles):
        order = rng.permutation(len(validation))
        for start in range(0, len(sets), 6):
            batch = sets[start:start + 6]
            frames = []
            for _, _, cols in batch:
                changed = validation.copy()
                changed[cols] = validation[cols].iloc[order].set_axis(validation.index)
                frames.append(changed)
            preds = predict(models, train, pd.concat(frames, ignore_index=True)).reshape(len(batch), -1)
            for (kind, name, _), pred in zip(batch, preds, strict=True):
                yield changes(kind, name, shuffle, pred)
        for col in ["DIST_KM", "LODGING_REGIME", "TRIP_REGIME"]:
            changed = original.copy()
            changed[col] = original[col].iloc[order].set_axis(original.index)
            yield changes("engineered", col, shuffle, predict_features(models, changed, scale, first_scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--distance-baseline", action="store_true")
    parser.add_argument("--folds", nargs="+", type=int, default=[2, 3, 4], choices=range(5))
    parser.add_argument("--shuffles", type=int, default=3)
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("--shuffles must be positive")
    x, y, groups, locked = prepare._split()
    x, y, groups = x[~locked].reset_index(drop=True), y[~locked], groups[~locked]
    records = []
    for fold, (tr, va) in enumerate(prepare._folds(groups, 100)):
        if fold in args.folds:
            models, members = fit_reference(x.iloc[tr], y[tr], x.iloc[va])
            if not args.distance_baseline:
                models, members[0] = correct_lightgbm(models, x.iloc[tr], y[tr], x.iloc[va])
            records.extend(measure(models, x.iloc[tr], x.iloc[va], y[va], trees.blend(members), fold, args.shuffles))
    pd.DataFrame(records, columns=["kind", "name", "fold", "shuffle", "delta_rmse", "delta_domestic", "delta_long_abroad"]).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
