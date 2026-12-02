"""Refit the travel-spending blend with a specified change to its inputs.
Usage: uv run --extra xgboost --with lightgbm --with catboost autoresearch/feature_ablation.py both --whole-blend --repeats 100
Author: Codex
Date: 2026-12-02
"""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

import cat
import cost_offset
import prepare
import trees
import xgb


def flag_features(trips, mode):
    prefixes = {"activities": ("ACTI_",), "companions": ("VIAJA_",),
                "both": ("ACTI_", "VIAJA_"), "compress": ("ACTI_", "VIAJA_")}
    if mode not in prefixes:
        return trips
    columns = [c for c in trips if c.startswith(prefixes[mode])]
    reduced = trips.drop(columns=columns)
    if mode == "compress":
        for prefix in prefixes[mode]:
            flags = trips.filter(regex="^" + prefix)
            count = flags.eq("Sí").sum(axis=1)
            reduced[prefix + "COUNT"] = count.where(flags.notna().any(axis=1), -1).astype(str)
    return reduced


def other_members(train, target, validation):
    members = [xgb.fit_predict(train, target, validation)]
    for loss in ["Tweedie:variance_power=1.5", "RMSE"]:
        with patch.dict(cat.CAT, loss_function=loss):
            members.append(cat.fit_predict(train, target, validation))
    return members


def changed_cost(train, target, validation, groups, mode):
    """Fit the cost member with one input change, retaining the original inner-fold groups."""
    categories = cost_offset.trip_categories

    def change_categories(trips):
        fields = categories(trips)
        if mode == "stages":
            fields["lodging_stages"] = fields["lodging"] + "|" + fields["BLOQUE_ETAPAS"]
            return fields
        if mode == "interactions":
            return fields.drop(columns=["route_booking", "route_payer"])
        web = trips.RESERV_TRANSP.eq("A través de web o App").fillna(False)
        fields.loc[web, "route_booking"] = fields.loc[web, "route_booking"].str.replace(
            "|other", "|online unspecified", regex=False)
        return fields

    with ExitStack() as stack:
        stack.enter_context(patch.object(prepare, "make_groups", return_value=groups))
        if mode in ("interactions", "booking", "stages"):
            stack.enter_context(patch.object(cost_offset, "trip_categories", change_categories))
        if mode == "distance":
            for module in (trees, cost_offset):
                stack.enter_context(patch.object(module, "dist_km", lambda x: np.full(len(x), np.nan)))
        return cost_offset.fit_predict(train, target, validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["activities", "companions", "both", "compress", "distance", "booking", "interactions", "stages"])
    parser.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2, 100])
    parser.add_argument("--whole-blend", action="store_true", help="Remove both flag blocks from every member.")
    args = parser.parse_args()
    if args.whole_blend and args.mode != "both":
        parser.error("--whole-blend requires the both ablation")
    trips, target, groups, locked = prepare._split()
    trips, target, groups = trips[~locked].reset_index(drop=True), target[~locked], groups[~locked]
    changed = flag_features(trips, args.mode)
    for repeat in args.repeats:
        scores = []
        for fold, (tr, va) in enumerate(prepare._folds(groups, repeat)):
            train, validation = trips.iloc[tr], trips.iloc[va]
            original = cost_offset.fit_predict(train, target[tr], validation)
            others = other_members(train, target[tr], validation)
            baseline = trees.blend([original, *others])
            modified = changed_cost(changed.iloc[tr], target[tr], changed.iloc[va], prepare.make_groups(train), args.mode)
            if args.whole_blend:
                others = other_members(changed.iloc[tr], target[tr], changed.iloc[va])
            candidate = trees.blend([modified, *others])
            scores.append([prepare.rmse(target[va], p) for p in (baseline, candidate)])
            print(repeat, fold, *scores[-1], flush=True)
        print("repeat", repeat, "mean baseline and candidate RMSE", *np.mean(scores, axis=0), flush=True)


if __name__ == "__main__":
    main()
