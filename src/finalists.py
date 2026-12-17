"""Purpose: refit the two fixed ETR finalists on the original survey.
Usage: uv run --frozen python -m src.finalists tarifa_3 --output submissions/tarifa_3.csv
       uv run --frozen python -m src.finalists v26_compacta --output submissions/v26_compacta.csv
Author: Codex
Date: 2026-12-17
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ID_COL, RECIPES_DIR, SEED, TARGET
from src.preprocessing.features import LEGACY_BLOCKS, get_cached_fold_features
from src.modeling.models import _price_weighted_cost, fit_predict_fold
from src.prediction.predict import _build_cfg, _tiered_respondent_knn_polish
from src.prediction.price_knn import _calibrate
from src.evaluation.validation import check_predictions, load_test, load_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FINALISTS)
    parser.add_argument("--output", type=Path, required=True, help="New CSV outside data/raw")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".csv" or output.is_relative_to(DATA_DIR.resolve()) or output.exists():
        parser.error("Choose an unused CSV path outside the raw data directory")

    train, bills = load_train()
    ids, trips = load_test()
    if len(train) != 6034 or len(ids) != 1509 or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected 6,034 training trips and 1,509 distinct test IDs")
    if not train.columns.equals(trips.columns) or ID_COL in train or TARGET in trips:
        raise ValueError("Incompatible survey predictors")

    euros = forecast(args.model, train, bills, trips)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: ids, TARGET: euros}).to_csv(output, index=False, mode="x")
    print(args.model, len(euros), "trips written to", output)


def _tarifa_3(train, bills, trips):
    """Fit the three single-seed models and blend by destination before calibration."""
    path = RECIPES_DIR / "v46_lecture_champion.json"
    support, _, tree = json.loads(path.read_text(encoding="utf-8"))["members"]
    lgb = _build_cfg(tree["config"])
    lgb.params["n_seeds"] = 1
    direct, *_ = fit_predict_fold(train, bills, trips, lgb, seed=SEED + 91000)

    svr = _build_cfg(support["config"])
    svr.blocks = tuple("hotel_prior" if b == "v46_prior" else b for b in svr.blocks
                       if b not in {"prior_v25", "prior_n31", "hte"})
    svr.params["nightly_share"] = "by_price"
    kernel = deepcopy(svr)
    svr.params.update(kernel="poly", degree=2, C=112, epsilon=8)
    kernel.params.update(estimator="krr", kernel="rbf", krr_alpha=1., rbf_gamma_mult=.35,
                         coef0=.3, gamma_wls=.95, imp_beta=.25, residual_power=1.,
                         residual_share=1., ohe_scale=.65)
    poly, *_ = fit_predict_fold(train, bills, trips, svr, seed=SEED + 90000)
    rbf, *_ = fit_predict_fold(train, bills, trips, kernel, seed=SEED + 90500)

    # Keep the original operation order for byte-identical CSV exports.
    europe = trips.PAISDEST.isin(["España", "Resto de Europa"])
    ratio = np.where(europe, .20 / .70, .10 / .85)
    estimate = poly + ratio * (rbf - poly)
    weight = np.where(europe, .30, .15)
    mean = (1 - weight) * estimate + weight * direct
    return np.maximum(14., mean + 0.317 * np.sqrt(np.maximum(mean, 1))), svr


def _v26_compacta(train, bills, trips):
    """Use members 2, 4 and 6 of v26 with regional hotel costs and fixed tree counts."""
    path = RECIPES_DIR / "v26_src_pure.json"
    members = json.loads(path.read_text(encoding="utf-8"))["members"]

    def member(number, rounds):
        cfg = _build_cfg(members[number - 1]["config"])
        cfg.n_inner_folds = 0
        cfg.params.update(n_seeds=1, drop_hte="hte" not in cfg.blocks)
        cfg.params["iterations" if cfg.model_type == "cat_es" else "n_estimators"] = rounds
        cfg.blocks = (*LEGACY_BLOCKS, "hotel_prior")
        if cfg.model_type == "cat_es" and cfg.params["drop_hte"]:
            cfg.blocks = tuple(b for b in cfg.blocks if b != "hte")
        seed = SEED + 90000 + 500 * (number - 1)
        return fit_predict_fold(train, bills, trips, cfg, seed=seed)[0], cfg

    nightly, cfg = member(2, 1500)
    payer, _ = member(4, 1050)
    cat, _ = member(6, 4500)
    return (nightly + payer + cat) / 3, cfg


FINALISTS = {"tarifa_3": _tarifa_3, "v26_compacta": _v26_compacta}


def forecast(model, train, bills, trips):
    """Given training bills and query predictors only, return finite nonnegative euros in query order."""
    base, cfg = FINALISTS[model](train, bills, trips)
    _, _, pipe = get_cached_fold_features(
        train, bills, trips, blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable, duration_mode=cfg.duration_mode,
        prior_slope_mode=cfg.prior_slope_mode, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=cfg.params["drop_hte"],
    )
    donors = _price_weighted_cost(pipe.nightly_full_oof_tr_, pipe.payer_oof_tr_, 14.)
    prices = _calibrate(train, bills, donors, trips, base)
    euros, _, _ = _tiered_respondent_knn_polish(train, bills, donors, trips, prices)
    if euros.shape != (len(trips),) or not np.isfinite(euros).all() or (euros < 0).any():
        raise ValueError("Invalid submission predictions")
    return check_predictions(euros, len(trips))


if __name__ == "__main__":
    main()
