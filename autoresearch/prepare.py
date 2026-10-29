"""Fixed evaluation harness for the KNN autoresearch loop. DO NOT EDIT.

The agent only edits train.py. This file defines the data split and the
metric, so every experiment is scored the same way and results stay comparable.

Protocol:
- Rows identical in all predictors form one group (see docs/data-notes.md:
  "Repeated rows"). Groups never cross a split, otherwise KNN finds a
  distance-0 copy of the validation row and the score is too optimistic.
- 20% of the groups are a LOCKBOX that the loop never sees. The loop is
  scored on the other 80% ("dev") with repeated grouped 5-fold CV.
  The lockbox is opened only by a human, once, at the end, to check that
  the CV gains are real and not CV overfitting.
- Metric: RMSE in euros (the competition metric). Lower is better.

fit_predict contract (implemented in train.py):
    fit_predict(X_train: DataFrame, y_train: ndarray, X_val: DataFrame) -> ndarray
    - X_* are raw rows from train.csv without ID and GASTOFI_TOTAL.
    - y_train is in euros. The return value must be predictions in euros.
    - All preprocessing must be fitted inside fit_predict, on X_train only.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("AR_DATA_DIR", ROOT / "data" / "raw"))  # override only for smoke tests
TARGET = "GASTOFI_TOTAL"
ID_COL = "ID"

SEED = 2026
LOCKBOX_FRAC = 0.20
N_FOLDS = 5
N_REPEATS = 3


def _load(name):
    path = DATA_DIR / name
    if not path.exists():
        sys.exit(f"Missing {path}. Download train.csv and test.csv from the Kaggle Data tab into data/raw/.")
    return pd.read_csv(path)


def load_train():
    df = _load("train.csv")
    return df.drop(columns=[ID_COL, TARGET]), df[TARGET].to_numpy(dtype=float)


def load_test():
    df = _load("test.csv")
    return df[ID_COL], df.drop(columns=[ID_COL])


def make_groups(X):
    """Group id per row: rows identical in every predictor share a group."""
    key = pd.util.hash_pandas_object(X, index=False)   # one 64-bit hash per row, NaN-safe
    return pd.factorize(key)[0]


def _split():
    X, y = load_train()
    groups = make_groups(X)
    rng = np.random.default_rng(SEED)
    uniq = rng.permutation(np.unique(groups))
    lock_groups = uniq[: int(round(LOCKBOX_FRAC * len(uniq)))]
    is_lock = np.isin(groups, lock_groups)
    return X, y, groups, is_lock


def _folds(groups, repeat):
    """Grouped K-fold: shuffle the groups, then deal them round-robin to folds."""
    rng = np.random.default_rng(SEED + 1 + repeat)
    uniq = rng.permutation(np.unique(groups))
    fold_of_group = dict(zip(uniq, np.arange(len(uniq)) % N_FOLDS))
    fold = np.array([fold_of_group[g] for g in groups])
    for f in range(N_FOLDS):
        yield np.where(fold != f)[0], np.where(fold == f)[0]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _check(p, n):
    p = np.asarray(p, dtype=float).reshape(-1)
    assert p.shape == (n,), f"fit_predict returned shape {p.shape}, expected ({n},)"
    assert np.isfinite(p).all(), "fit_predict returned NaN or inf"
    return p


def evaluate(fit_predict):
    """Repeated grouped CV on the dev part. Prints the summary the loop greps."""
    t0 = time.time()
    X, y, groups, is_lock = _split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]
    scores = []
    for r in range(N_REPEATS):
        for tr, va in _folds(gd, r):
            p = _check(fit_predict(Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
            scores.append(rmse(yd[va], p))
    scores = np.array(scores)
    baseline = rmse(yd, np.full(len(yd), yd.mean()))
    print("---")
    print(f"val_rmse:      {scores.mean():.2f}")
    print(f"val_rmse_std:  {scores.std(ddof=1):.2f}")
    print(f"mean_baseline: {baseline:.2f}")
    print(f"n_dev_rows:    {len(yd)}")
    print(f"n_fits:        {len(scores)}")
    print(f"seconds:       {time.time() - t0:.1f}")
    return scores.mean()


def lockbox(fit_predict):
    """Train on all dev rows, score once on the lockbox. Humans only, at the end."""
    X, y, groups, is_lock = _split()
    p = _check(fit_predict(X[~is_lock], y[~is_lock], X[is_lock]), int(is_lock.sum()))
    print(f"lockbox_rmse: {rmse(y[is_lock], p):.2f}  (n={int(is_lock.sum())})")


def write_submission(fit_predict, name):
    """Fit on the full train.csv and write submissions/<name>.csv. Never uploads anything."""
    X, y = load_train()
    ids, Xt = load_test()
    p = _check(fit_predict(X, y, Xt), len(Xt))
    assert len(p) == 1509, f"expected 1509 test rows, got {len(p)}"
    assert (p >= 0).all(), "negative predictions"
    out = ROOT / "submissions" / f"{name}.csv"
    pd.DataFrame({ID_COL: ids, TARGET: p}).to_csv(out, index=False)
    print(f"wrote {out}")
