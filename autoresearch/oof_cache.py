"""Purpose: cache out-of-fold predictions of a slow model for blending experiments.
Usage: uv run [--with catboost] autoresearch/oof_cache.py {knn,cat}   (writes autoresearch/cache/<name>.npz)
Author: Claude
Date: 2026-12-01

Each entry is keyed by the validation row positions of one dev fold, so trees.py
can look it up inside fit_predict. Fold assignment comes from prepare.py, so
the cached predictions are true out-of-fold predictions for the same folds.
"""

import hashlib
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


@cache
def load(name):
    """POST: {fold_key: euro predictions} for every dev fold (loaded once, then shared)."""
    path = CACHE / f"{name}.npz"
    assert path.exists(), f"missing {path}; run oof_cache.py {name} first"
    return dict(np.load(path))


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
    np.savez(CACHE / f"{name}.npz", **out)
    print(f"val_rmse: {np.mean(scores):.2f}")


if __name__ == "__main__":
    main()
