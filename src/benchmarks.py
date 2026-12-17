"""Purpose: compare the ten slide 7 models using the same 20 grouped folds.
Usage: uv run --frozen python -m src.benchmarks course
       uv run --frozen python -m src.benchmarks tarifa_3
Author: Codex
Date: 2026-12-17
"""

import argparse
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import ALL_REPEATS, ID_COL, RECIPES_DIR, SEED, TARGET
from src.preprocessing.features import TRIP_PRIORS
from src.finalists import FINALISTS, forecast
from src.prediction.predict import _donor_prices, _recipe_prices, _tiered_respondent_knn_polish
from src.prediction.price_knn import _calibrate
from src.modeling.priors import duration_scale
from src.evaluation.scorecard import scorecard
from src.evaluation.validation import check_predictions, get_dev_split, grouped_folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", choices=["course", "costs", "v36", "v47", *FINALISTS])
    selection = parser.parse_args().selection
    trips, bills, groups = get_dev_split()
    predictions = {}
    for i, repeat in enumerate(ALL_REPEATS):
        for fold, (tr, va) in enumerate(grouped_folds(groups, repeat)):
            if np.intersect1d(groups[tr], groups[va]).size:
                raise ValueError("Overlapping train and validation groups")
            seed = SEED + 100 * repeat + fold
            for name, p in _fold(selection, trips.iloc[tr], bills[tr], trips.iloc[va], seed):
                if name not in predictions:
                    predictions[name] = np.full((len(ALL_REPEATS), len(bills)), np.nan)
                if not np.isnan(predictions[name][i, va]).all():
                    raise ValueError("Duplicate validation predictions")
                predictions[name][i, va] = check_predictions(p, len(va))
        print("Finished repeat", repeat, flush=True)
    table, _ = scorecard(bills, predictions, groups, ALL_REPEATS)
    print(table[["model", "mean_rmse", "sd", "mae", "p95_ae", "r2", "bias"]].round(4).to_string(index=False))


NUMERIC = ["NPERNOC", "GRADO_SATISF", "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS", "EDAD", "MH"]


def _basic_matrix(train, valid):
    """Fit on training predictors only. Preserve survey skips and flag missing numeric values."""
    cats = train.columns.difference([*NUMERIC, "ANYO", "MES"])
    assert len(cats) == 83 and "CCAA_RESIDENCIA" in cats and not {ID_COL, TARGET}.intersection(cats)
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=False)
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler().fit(imputer.fit_transform(train[NUMERIC]))

    def categories(x):
        return x[cats].astype("string").fillna("Not applicable")

    def encode(x):
        return np.column_stack((scaler.transform(imputer.transform(x[NUMERIC])), encoder.transform(categories(x))))

    encoder.fit(categories(train))
    return encode(train), encode(valid)


def _cost_models():
    ridge, payer, ridge_alpha, payer_alpha = TRIP_PRIORS["v46_prior"]
    shared = dict(include_foreign_born=True, include_abroad_lux=True, include_v36_sharing=True)
    return (
        ridge(alpha=ridge_alpha, include_v25_physics=True, include_v35_sharing=True, **shared),
        payer(alpha=payer_alpha, tweedie_power=1.35, **shared),
    )


def _course(train, y, valid, seed):
    """Fit the three survey baselines on the same training-only design."""
    a, b = _basic_matrix(train, valid)
    yield "knn", KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=1).fit(a, y).predict(b)
    tree = DecisionTreeRegressor(max_depth=9, min_samples_leaf=8, random_state=seed)
    yield "cart", tree.fit(a, y).predict(b)
    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=.6, n_jobs=1, random_state=seed)
    yield "forest", forest.fit(a, y).predict(b)


def _costs(train, y, valid):
    """Compare two Ridge specifications and the regional cost blend."""
    a, b = _basic_matrix(train, valid)
    yield "ridge", Ridge(alpha=10).fit(a, y).predict(b)
    c, d = _basic_matrix(*(x.assign(NPERNOC=np.log1p(x["NPERNOC"])) for x in (train, valid)))
    s, t = duration_scale(train), duration_scale(valid)
    yield "duration_ridge", t * Ridge(alpha=10).fit(c, y / s, sample_weight=s / s.mean()).predict(d)
    ridge, payer = _cost_models()
    r = ridge.fit(train, y).predict(valid)
    p = payer.fit(train, y).predict(valid)
    yield "regional_mix", .55 * r + .45 * p


def _fold(selection, train, bills, valid, seed):
    """Use training bills only, retaining the original floor and adjustments of each family."""
    if selection in ("course", "costs"):
        methods = _course(train, bills, valid, seed) if selection == "course" else _costs(train, bills, valid)
        for name, prices in methods:
            yield name, np.maximum(14., prices)
    elif selection in FINALISTS:
        yield selection, forecast(selection, train, bills, valid)
    else:
        version = {"v36": "v36", "v47": "v46"}[selection]
        path = RECIPES_DIR / f"{version}_lecture_champion.json"
        recipe = json.loads(path.read_text(encoding="utf-8"))
        prices = _recipe_prices(train, bills, valid, recipe, SEED + 90000, seed_mult=2)
        donors = _donor_prices(train, bills, recipe)
        if selection == "v47":
            prices = _calibrate(train, bills, donors, valid, prices)
        yield selection, _tiered_respondent_knn_polish(train, bills, donors, valid, prices)[0]


if __name__ == "__main__":
    main()
