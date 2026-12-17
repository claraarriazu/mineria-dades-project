"""Load survey data, create grouped folds and compute error diagnostics."""

import sys

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ID_COL, LOCKBOX_FRAC, N_FOLDS, NON_MARKET_LODGING, SEED, TARGET


def _load_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        sys.exit(
            f"Missing {path}. Download train.csv and test.csv from Kaggle into data/raw/."
        )
    return pd.read_csv(path, encoding="utf-8")


def load_train():
    """Load raw training predictors and target array (euros)."""
    df = _load_csv("train.csv")
    return df.drop(columns=[ID_COL, TARGET]), df[TARGET].to_numpy(dtype=float)


def load_test():
    """Load test IDs and raw test predictors."""
    df = _load_csv("test.csv")
    return df[ID_COL].copy(), df.drop(columns=[ID_COL])


def make_groups(X_raw: pd.DataFrame) -> np.ndarray:
    """Group ID per row: rows identical in all raw predictors share one group."""
    key = pd.util.hash_pandas_object(X_raw, index=False)
    return pd.factorize(key)[0]


def get_dev_split():
    """Return the exact 4,823-row dev split (lockbox 1,211 rows strictly untouched)."""
    X, y = load_train()
    groups = make_groups(X)
    rng = np.random.default_rng(SEED)
    uniq = rng.permutation(np.unique(groups))
    lock_groups = uniq[: int(round(LOCKBOX_FRAC * len(uniq)))]
    is_lock = np.isin(groups, lock_groups)
    return (
        X.loc[~is_lock].reset_index(drop=True),
        y[~is_lock],
        groups[~is_lock],
    )


def grouped_folds(groups: np.ndarray, repeat: int, n_folds: int = N_FOLDS):
    """Deterministic grouped K-fold splitter matching autoresearch/prepare.py."""
    rng = np.random.default_rng(SEED + 1 + repeat)
    uniq = rng.permutation(np.unique(groups))
    fold_of_group = dict(zip(uniq, np.arange(len(uniq)) % n_folds))
    fold = np.array([fold_of_group[g] for g in groups])
    for f in range(n_folds):
        yield np.where(fold != f)[0], np.where(fold == f)[0]


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    """Raw-euro Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def check_predictions(p, n: int) -> np.ndarray:
    """Validate shape and finiteness of prediction vector."""
    arr = np.asarray(p, dtype=float).reshape(-1)
    assert arr.shape == (n,), f"Expected shape ({n},), got {arr.shape}"
    assert np.isfinite(arr).all(), "Predictions contain NaN or inf"
    return arr


def compute_diagnostics(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    oof_by_repeat: dict[int, np.ndarray],
    groups: np.ndarray,
    train_rmses: list[float] | None = None,
    best_iters: list[float] | None = None,
) -> dict:
    """Compute fold metrics, subgroup RMSEs, and spending-bucket error breakdown."""
    repeats = sorted(oof_by_repeat.keys())
    fold_rmses = []
    rep_means = {}
    sq_all = []
    err_all = []

    for r in repeats:
        p = oof_by_repeat[r]
        r_folds = []
        for _, va in grouped_folds(groups, r):
            r_folds.append(rmse(y[va], p[va]))
        rep_means[f"r{r}"] = round(float(np.mean(r_folds)), 4)
        fold_rmses.extend(r_folds)
        err_all.append(p - y)
        sq_all.append((y - p) ** 2)

    fold_arr = np.asarray(fold_rmses, dtype=float)
    sq_mean = np.mean(sq_all, axis=0)
    err_mean = np.mean(err_all, axis=0)

    long71_mask = (
        ~X_raw["PAISDEST"].isin(["España", "Resto de Europa"])
        & (X_raw["NPERNOC"] >= 14)
    ).to_numpy()
    disagree_mask = (
        X_raw["ALOJAPRIN"].isin(NON_MARKET_LODGING) == X_raw["GASTO_ALOJA"].eq("Sí")
    ).to_numpy()

    buckets = {}
    tot_sq = float(sq_mean.sum())
    for label, lo, hi in [
        ("0_500", 0.0, 500.0),
        ("500_1000", 500.0, 1000.0),
        ("1000_2000", 1000.0, 2000.0),
        ("2000_3500", 2000.0, 3500.0),
        ("3500_plus", 3500.0, float("inf")),
    ]:
        m = (y >= lo) & (y < hi)
        if m.any():
            buckets[label] = {
                "n": int(m.sum()),
                "rmse": round(float(np.sqrt(sq_mean[m].mean())), 2),
                "bias": round(float(err_mean[m].mean()), 2),
                "se_share_pct": round(100.0 * float(sq_mean[m].sum()) / tot_sq, 2),
            }

    val_mean = float(fold_arr.mean())
    train_mean = float(np.mean(train_rmses)) if train_rmses else None
    out = {
        "n_repeats": len(repeats),
        "n_folds_total": int(len(fold_arr)),
        "val_rmse": round(val_mean, 4),
        "fold_sd": round(float(fold_arr.std(ddof=1)) if len(fold_arr) > 1 else 0.0, 4),
        "max_fold": round(float(fold_arr.max()), 4),
        "min_fold": round(float(fold_arr.min()), 4),
        "pooled_rmse": round(float(np.sqrt(sq_mean.mean())), 4),
        "rep_means": rep_means,
        "long71_rmse": round(float(np.sqrt(sq_mean[long71_mask].mean())), 4),
        "disagree_rmse": round(float(np.sqrt(sq_mean[disagree_mask].mean())), 4),
        "buckets": buckets,
    }
    if train_mean is not None:
        out["train_rmse"] = round(train_mean, 4)
        out["overfit_gap"] = round(val_mean - train_mean, 4)
    if best_iters:
        valid_iters = [float(x) for x in best_iters if x is not None and np.isfinite(x)]
        if valid_iters:
            out["best_iter_mean"] = round(float(np.mean(valid_iters)), 1)
    return out


def paired_bootstrap_ci(
    groups: np.ndarray,
    sq_base: np.ndarray,
    sq_cand: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> tuple[float, float]:
    """Group-level paired bootstrap 95% CI for pooled RMSE(cand) - RMSE(base)."""
    uniq = np.unique(groups)
    g_to_idx = {}
    for i, g in enumerate(groups):
        g_to_idx.setdefault(g, []).append(i)
    g_sum_b = np.array([sq_base[g_to_idx[g]].sum() for g in uniq])
    g_sum_c = np.array([sq_cand[g_to_idx[g]].sum() for g in uniq])
    g_cnt = np.array([len(g_to_idx[g]) for g in uniq], dtype=float)
    rng = np.random.default_rng(seed)
    n_g = len(uniq)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        tot = g_cnt[idx].sum()
        deltas[i] = np.sqrt(g_sum_c[idx].sum() / tot) - np.sqrt(g_sum_b[idx].sum() / tot)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
