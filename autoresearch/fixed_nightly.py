"""Estimate fixed and duration-dependent spending from trip totals.
Usage: uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/fixed_nightly.py
Author: Codex
Date: 2026-12-02
"""

import argparse
import hashlib
import subprocess
from functools import partial

import numpy as np
from lightgbm import LGBMRegressor
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

import cost_offset
import prepare
import trees
from feature_ablation import changed_cost, other_members
from oof_cache import fold_key


def cost_features(trips):
    categories = cost_offset.trip_categories(trips)
    fixed = categories[["PAISDEST", "TRANSPRIN", "PAISDEST_TRANSPRIN", "route_booking",
                        "route_payer", "PAQUETE", "LOW_COST", "GASTO_BIENDUR"]]
    nightly = categories[["PAISDEST", "ALOJAPRIN", "lodging", "PAISDEST_lodging",
                          "PAQUETE", "PAGO_ALOJA", "TIPOVIAJ", "NESTR_PPAL", "GASTO_BAREST"]]
    return fixed, nightly


def cost_matrix(trips, route, lodging, fixed, nightly, duration):
    powers = {"linear": 1.0, "sqrt": 0.5}
    power = (np.where(trips.GASTO_ALOJA.eq("Sí"), 1.0, 0.5)[:, None]
             if duration == "lodging_spend" else powers[duration])
    # Reference units keep penalties comparable across duration and distance terms.
    exposure = (trips.NPERNOC.to_numpy(float)[:, None] / 5) ** power
    km = np.nan_to_num(cost_offset.dist_km(trips))[:, None] / 500
    return hstack([fixed.transform(route), km, nightly.transform(lodging).multiply(exposure), exposure],
                  format="csr")


def predict_components(train, target, validation, duration, features=cost_features):
    """Fit a fixed trip component and a recurring component jointly on training totals."""
    route, lodging = features(train)
    fixed = OneHotEncoder(handle_unknown="ignore").fit(route)
    nightly = OneHotEncoder(handle_unknown="ignore").fit(lodging)
    model = Ridge(alpha=10, solver="lsqr", tol=1e-7)
    model.fit(cost_matrix(train, route, lodging, fixed, nightly, duration), target)
    return np.maximum(model.predict(cost_matrix(validation, *features(validation), fixed, nightly, duration)), 0)


def corrected_nightly(train, target, validation, expected, features, recipe):
    """Learn a euro correction to square-root nightly costs from grouped out-of-fold estimates."""
    # Each correction target uses a cost estimate fitted outside its predictor group.
    cost = np.empty(len(train))
    for tr, va in prepare._folds(prepare.make_groups(train), 0):
        cost[va] = predict_components(train.iloc[tr], target[tr], train.iloc[va], "sqrt", features)
    train_features, val_features = trees.booster_features(train, validation)
    scale = trees.night_scale(train)
    train_features["EXPECTED_COST"] = cost
    val_features["EXPECTED_COST"] = expected
    objectives = {
        "single": ["regression"],
        "bagged": ["regression", "regression"],
        "robust_mix": ["regression", "huber"],
    }
    corrections = []
    for offset, loss in enumerate(objectives[recipe]):
        settings = dict(cost_offset.LGB, objective=loss)
        model = LGBMRegressor(**settings, random_state=cost_offset.RS + offset, n_jobs=1)
        model.fit(train_features, (target - cost) / scale, sample_weight=scale**2)
        corrections.append(model.predict(val_features))
    return np.maximum(expected + np.mean(corrections, axis=0) * trees.night_scale(validation), 0)


def lodging_disagrees(trips):
    return trips.ALOJAPRIN.isin(trees.NON_MARKET) == trips.GASTO_ALOJA.eq("Sí")


FEATURE_TRIALS = {
    "fare": {"fare"}, "budget": {"budget"}, "combined": {"fare", "budget"},
    "province": {"province"}, "province_budget": {"province", "budget"},
}


def nightly_member(train, target, validation, mode):
    if mode in ["linear", "sqrt", "lodging_spend"]:
        return predict_components(train, target, validation, mode)
    features = (partial(travel_cost_features, mode=mode) if mode in FEATURE_TRIALS
                else cost_features)
    plain = predict_components(train, target, validation, "sqrt", features)
    recipe = mode if mode in ("bagged", "robust_mix") else "single"
    corrected = corrected_nightly(train, target, validation, plain, features, recipe)
    if mode == "corrected":
        return corrected
    if mode not in FEATURE_TRIALS and mode not in ("selective", "bagged", "robust_mix"):
        raise ValueError(f"Unknown nightly model: {mode}")
    return np.where(lodging_disagrees(validation), plain, corrected)


def travel_cost_features(trips, mode):
    """Expand the fixed fare and recurring lodging terms using observed survey answers."""
    fixed, nightly = cost_features(trips)
    terms = FEATURE_TRIALS[mode]
    if "fare" in terms:
        fixed = fixed.assign(
            transport_booking=trips.TRANSPRIN + "|" + trips.ANT_TRANSP.fillna("NA"),
            transport_paid=trips.TRANSPRIN + "|" + trips.GASTO_TRANS,
            package_transport=trips.PAQ_TRANSP.fillna("NA"),
        )
    if "budget" in terms:
        nightly = nightly.assign(
            income=trips.INGR_HOG,
            income_market=trips.INGR_HOG + "|" + trips.ALOJAPRIN.isin(trees.NON_MARKET).astype(str),
            stars_region=trips.NESTR_PPAL.fillna("NA") + "|" + trips.PAISDEST,
        )
    if "province" in terms:
        nightly = nightly.assign(
            destination_region=trips.CCAADEST,
            destination_province=trips.PROVDEST,
            region_market=trips.CCAADEST + "|" + trips.ALOJAPRIN.isin(trees.NON_MARKET).astype(str),
        )
    return fixed, nightly


def blend_nightly(payer, train, target, validation, mode):
    """Combine the payer blend and a training-fold estimate of fixed and nightly costs in euros."""
    component = nightly_member(train, target, validation, mode)
    return 0.8 * payer + 0.2 * component


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparisons = {
        "simple": ["linear", "sqrt", "lodging_spend"],
        "corrected": ["corrected"],
        "selective": ["selective"],
        "travel_cost": ["selective", "fare", "budget", "combined"],
        "correction": ["selective", "bagged", "robust_mix"],
        "budget_prior": ["selective", "budget", "dual_budget"],
        "geography": ["selective", "province", "province_budget"],
    }
    parser.add_argument("--mode", choices=comparisons, default="simple")
    parser.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2, 100])
    args = parser.parse_args()
    modes = comparisons[args.mode]
    print("RMSE columns:", "payer", *modes, flush=True)
    trips, target, groups, locked = prepare._split()
    trips, target, groups = trips[~locked].reset_index(drop=True), target[~locked], groups[~locked]
    archive = prepare.ROOT / "data/processed/cost_blend_ab13a71_seed0_oof.npz"
    reference = np.load(archive) if archive.exists() else {}
    if reference:
        assert str(reference["__model_commit__"]) == subprocess.check_output(
            ["git", "rev-parse", "ab13a71^{commit}"], text=True).strip()
        assert str(reference["__train_sha256__"]) == hashlib.sha256((prepare.DATA_DIR / "train.csv").read_bytes()).hexdigest()
    lodging = lodging_disagrees(trips)
    long = trips.NPERNOC.gt(14) & ~trips.PAISDEST.isin(["España", "Resto de Europa"])
    for repeat in args.repeats:
        folds, squared = [], np.empty((len(trips), 1 + len(modes)))
        for tr, va in prepare._folds(groups, repeat):
            train, val = trips.iloc[tr], trips.iloc[va]
            payer = changed_cost(train, target[tr], val, prepare.make_groups(train), "payer_duration")
            key = fold_key(va)
            if key in reference:
                old = cost_offset.fit_predict(train, target[tr], val)
                baseline = reference[key] + trees.STRETCH / 4 * (payer - old)
            else:
                baseline = trees.blend([payer, *other_members(train, target[tr], val)])
            predictions = {"payer": baseline}
            for duration in modes:
                if duration == "dual_budget":
                    alternative = changed_cost(train, target[tr], val, prepare.make_groups(train), "budget_duration")
                    # The cost member is one quarter of the payer blend, which has 80% weight.
                    predictions[duration] = predictions["budget"] + 0.8 * trees.STRETCH / 4 * (alternative - payer)
                else:
                    predictions[duration] = blend_nightly(baseline, train, target[tr], val, duration)
            for p in predictions.values():
                prepare._check(p, len(va))
            squared[va] = (np.column_stack(list(predictions.values())) - target[va, None]) ** 2
            folds.append(np.sqrt(squared[va].mean(axis=0)))
            print("fold", repeat, len(folds), folds[-1], flush=True)
        for label, mask in [("lodging", lodging), ("long", long)]:
            print(label, repeat, np.sqrt(squared[mask].mean(axis=0)), flush=True)
        print("mean", repeat, np.mean(folds, axis=0), flush=True)


if __name__ == "__main__":
    main()
