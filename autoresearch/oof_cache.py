"""Purpose: cache out-of-fold predictions of a slow model for blending experiments.
Usage: uv run --extra xgboost --with catboost --with lightgbm autoresearch/oof_cache.py {knn,cat,cat_rmse}   (writes autoresearch/cache/<name>.npz)
Author: Claude
Date: 2026-12-01

Each entry is keyed by the validation row positions of one dev fold, so trees.py
can look it up inside fit_predict. Fold assignment comes from prepare.py, so
the cached predictions are true out-of-fold predictions for the same folds.
Each file also stores a fingerprint of the code that produced it; load() refuses a
file whose fingerprint differs from the current code, so CV never scores a stale recipe.
"""

import hashlib
import inspect
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

import prepare

CACHE = Path(__file__).resolve().parent / "cache"
MODELS = {"knn": "train", "cat": "cat", "cat_rmse": "cat"}   # cache name -> module with fit_predict (slow models)


def fold_key(index):
    """Stable key for one validation fold: hash of its dev row positions."""
    return hashlib.sha1(np.asarray(index, dtype=np.int64).tobytes()).hexdigest()


def recipe(name):
    """Fingerprint of everything the cached model's predictions depend on: its cache name
    (loss variant), its module source, the TREES_SEED offset and, if it uses them, trees.py's shared feature step
    and duration scale (source and current constants)."""
    source = (Path(__file__).resolve().parent / f"{MODELS[name]}.py").read_text(encoding="utf-8")
    parts = [name, source, os.environ.get("TREES_SEED", "0")]   # seed offset changes the predictions
    if "from trees import" in source:
        import geo
        import trees
        parts += [inspect.getsource(trees.fold_features), inspect.getsource(trees.lodging_regime),
                  inspect.getsource(trees.night_scale), inspect.getsource(geo),
                  repr((trees.NIGHT_OFFSET, trees.NIGHT_POWER, sorted(trees.NON_MARKET)))]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()


@cache
def load(name):
    """POST: {fold_key: euro predictions} for every dev fold, built by the current code."""
    path = CACHE / f"{name}.npz"
    assert path.exists(), f"missing {path}; run oof_cache.py {name} first"
    preds = dict(np.load(path))
    stored = str(preds.pop("__recipe__", "none"))
    assert stored == recipe(name), f"{path} was built by different code; rerun oof_cache.py {name}"
    return preds


def main():
    # 1. Pick the model whose predictions we cache.
    name = sys.argv[1]
    assert name in MODELS, f"choose one of {sorted(MODELS)}"
    import importlib
    import torch
    model = importlib.import_module(MODELS[name])
    if name == "cat_rmse":                                  # squared-loss CatBoost variant
        model.CAT["loss_function"] = "RMSE"
    torch.manual_seed(prepare.SEED)

    # 2. Replay prepare.evaluate's folds and store every validation prediction.
    X, y, groups, is_lock = prepare._split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]
    out, scores = {}, []
    for r in range(prepare.N_REPEATS):
        for tr, va in prepare._folds(gd, r):
            p = prepare._check(model.fit_predict(Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
            out[fold_key(va)] = p
            scores.append(prepare.rmse(yd[va], p))
            print(f"fold {len(scores)}: {scores[-1]:.2f}", flush=True)

    # 3. Save and report the same score evaluate() would print.
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{name}.npz", __recipe__=recipe(name), **out)
    print(f"val_rmse: {np.mean(scores):.2f}")


if __name__ == "__main__":
    main()
