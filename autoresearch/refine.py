"""Purpose: refine the winning development-CV tree model from completed sweeps.
Usage: uv run --locked --extra xgboost autoresearch/refine.py
Author: Codex
Date: 2026-11-30
"""

import argparse
import csv
import json
from functools import partial
from math import prod
from pathlib import Path

from sklearn.model_selection import ParameterSampler

import boosting
import forest_boosting
from prepare import SEED, evaluate

SWEEPS = (
    ("hist", "boosting-results.tsv", 122),
    ("xgboost", "xgboost-results.tsv", 65),
    ("xgboost", "xgboost-results-cuda.tsv", 65),
    ("forest", "forest-boosting-results.tsv", 176),
)
HIST_PROBE = {
    "add_counts": False,
    "l2_regularization": 1.0,
    "learning_rate": 0.065,
    "max_features": 0.8,
    "max_iter": 250,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 10,
}
LOCAL = {
    "hist": boosting.SPACE | {
        "learning_rate": [0.02, 0.025, 0.035, 0.05, 0.065, 0.08, 0.1, 0.12, 0.15],
        "max_iter": [100, 150, 200, 250, 300, 400, 500, 650, 800, 1000],
        "max_leaf_nodes": [5, 7, 11, 15, 23, 31, 47, 63, 95],
        "min_samples_leaf": [5, 10, 15, 20, 30, 40, 60, 80],
    },
    "xgboost": boosting.XGB_SPACE | {
        "learning_rate": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.13],
        "n_estimators": [180, 250, 325, 400, 500, 650, 800, 1000],
        "max_depth": [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "min_child_weight": [1, 2, 4, 8, 12, 18, 24, 32],
    },
    "forest": forest_boosting.SPACE | {
        "n_estimators": [160, 240, 320],
        "max_depth": [8, 12, 16, 20, 26, None],
    },
}


def load_sweeps(directory):
    """PRE: input TSVs use the sweep schemas. POST: scored configurations per model family."""
    for family, filename, expected in SWEEPS:
        with (directory / filename).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if len(rows) != expected:
            raise ValueError(f"{filename}: expected {expected} completed evaluations, found {len(rows)}")
        for row in rows:
            score = float(row["val_rmse"])
            if family == "forest":
                weight = float(row["forest_weight"])
                if weight > 0:
                    yield score, family, json.loads(row["forest"]), weight, json.loads(row["boosting"])
            elif row["trial"] != "cart":
                yield score, family, json.loads(row["params"]), None, None


def nearby(values, anchor):
    if anchor not in values:
        return values
    center = values.index(anchor)
    return values[max(center - 1, 0):center + 2]


def candidates(family, incumbent, round_number, seen, limit):
    # 1. Explore only the incumbent setting and its neighbours for each knob.
    space = {key: nearby(values, incumbent.get(key)) for key, values in LOCAL[family].items()}
    pool_size = prod(len(values) for values in space.values())
    pool = ParameterSampler(space, n_iter=min(pool_size, 8 * limit), random_state=SEED + round_number)
    for settings in pool:
        params = incumbent | settings
        if family == "xgboost":
            params["device"] = "cuda"
        recipe = json.dumps(params, sort_keys=True)
        if recipe not in seen:
            seen.add(recipe)
            yield params
            limit -= 1
            if limit == 0:
                return


def refine(initial, seen, rounds, trials, stream):
    best, family, incumbent, weight, boost_params = initial
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow(["round", "family", "val_rmse", "forest_weight", "params", "boosting"])
    writer.writerow([0, family, f"{best:.8f}", weight, json.dumps(incumbent), json.dumps(boost_params)])
    stream.flush()
    fit = boosting.fit_xgboost if family == "xgboost" else boosting.fit_predict
    folds = list(forest_boosting.prepare_folds(boost_params)) if family == "forest" else None
    for round_number in range(1, rounds + 1):
        # 2. Compare candidate RMSE on the same development folds.
        weights = sorted({min(1.0, max(0.01, weight + delta)) for delta in (-0.05, -0.025, 0, 0.025, 0.05)}) if folds else []
        for params in candidates(family, incumbent, round_number, seen, trials):
            recipe = json.dumps(params, sort_keys=True)
            print(f"trial {round_number} {family} {recipe}", flush=True)
            if folds:
                scores = forest_boosting.score_forest(folds, weights=weights, **params).mean(axis=0)
                i = scores.argmin()
                score, blend = float(scores[i]), weights[i]
            else:
                score, blend = evaluate(partial(fit, **params)), None
            writer.writerow([round_number, family, f"{score:.8f}", blend, recipe, json.dumps(boost_params)])
            stream.flush()
            if score < best:
                best, incumbent, weight = score, params, blend
                print(f"best_so_far: {best:.4f} {family} weight={weight} {recipe}", flush=True)
    print(f"best: {best:.4f} {family} weight={weight} {json.dumps(incumbent, sort_keys=True)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("refine-results.tsv"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    if args.rounds < 1 or args.trials < 1:
        parser.error("--rounds and --trials must be positive")
    scored = list(load_sweeps(args.directory))
    # Recheck the promising candidate found during the refinement smoke run.
    print(f"histogram boosting probe: {json.dumps(HIST_PROBE, sort_keys=True)}", flush=True)
    probe_score = evaluate(partial(boosting.fit_predict, **HIST_PROBE))
    scored.append((probe_score, "hist", HIST_PROBE, None, None))
    winner = min(scored, key=lambda row: row[0])
    print(f"initial winner: {winner}", flush=True)
    seen = {json.dumps(params, sort_keys=True) for _, family, params, _, _ in scored if family == winner[1]}
    with args.results.open("x", encoding="utf-8", newline="") as stream:
        refine(winner, seen, args.rounds, args.trials, stream)


if __name__ == "__main__":
    main()
