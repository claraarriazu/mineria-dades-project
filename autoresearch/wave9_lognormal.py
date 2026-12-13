"""Wave 9: Log-normal, quantile and uncertainty estimates for travel spending."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
from geo import dist_km


def _fit_het_sigma2(X_tr, log_resid_sq, X_va, base_var=None):
    """Estimate smooth heteroscedastic log-variance sigma^2(x) via shallow Ridge/LGBM."""
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    model = LGBMRegressor(
        objective="regression", n_estimators=200, learning_rate=0.03,
        num_leaves=7, min_child_samples=50, subsample=0.7, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=20.0, random_state=trees.RS + 999,
        n_jobs=2, verbose=-1,
    )
    model.fit(tr, np.clip(log_resid_sq, 0.0, 1.5))
    s2 = np.clip(model.predict(va), 0.005, 0.25)
    return s2


def _add_log_hte(X_tr, y_tr, X_va):
    """Hierarchical TE on log(y) / duration-adjusted log(y) — leak-free grouped OOF."""
    return wave5_hte.add_hier_te(X_tr, y_tr, X_va)


# ---------------------------------------------------------------------------
# 1. Pure Parametric Additive Log-Linear Ridge (zero tree-capping!)
# ---------------------------------------------------------------------------

def _log_ridge_design(df, enc_cat=None, enc_slope=None):
    cats = cost_offset.trip_categories(df)
    cats["SOLO_ALOJA"] = (df["MIEMV"] == 1).astype(str) + "|" + cats["GASTO_ALOJA"]
    cats["PAIS_STARS"] = cats["PAISDEST"] + "|" + cats["NESTR_PPAL"]
    cats["PAIS_INGR"] = cats["PAISDEST"] + "|" + cats["INGR_HOG"]
    cats["IS_CRUISE"] = ((df["TRANSPRIN"] == "Crucero") | (df["ALOJAPRIN"] == "Crucero")).astype(str)

    slope_cols = ["lodging", "PAISDEST", "TRANSPRIN", "PAQUETE", "GASTO_ALOJA", "INGR_HOG"]
    fit_mode = enc_cat is None
    if fit_mode:
        enc_cat = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(cats)
        enc_slope = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(cats[slope_cols])

    M_cat = enc_cat.transform(cats)
    M_slp = enc_slope.transform(cats[slope_cols])

    n = df["NPERNOC"].to_numpy(float)
    log_n = np.log1p(n)[:, None]
    log_n2 = (log_n ** 2) / 10.0
    sqrt_n = np.sqrt(n)[:, None] / 4.0
    km = np.log1p(np.nan_to_num(dist_km(df), nan=0.0) / 100.0)[:, None]
    dom = s7.domain_features(df)[w7.COMPACT_DOMAIN_COLS].to_numpy(float)
    dom_scaled = np.column_stack([
        dom[:, 0] / 3000.0, dom[:, 1] / 2000.0, dom[:, 2], dom[:, 3],
        np.log1p(dom[:, 4]), dom[:, 5] / 5.0, np.log1p(dom[:, 6]),
        dom[:, 7] / 5.0, dom[:, 8] / 5.0, dom[:, 9], dom[:, 10], dom[:, 11],
    ])

    X_mat = hstack([
        M_cat,
        M_slp.multiply(log_n),
        M_slp.multiply(sqrt_n),
        csr_matrix(np.hstack([log_n, log_n2, sqrt_n, km, dom_scaled])),
    ], format="csr")
    return X_mat, enc_cat, enc_slope


def fit_predict_ridge_log_het(X_tr, y_tr, X_va, alpha=30.0):
    """Additive Ridge in log(y) space + grouped OOF heteroscedastic smearing."""
    log_y = np.log(np.maximum(y_tr, 1.0))
    w_tr = trees.night_scale(X_tr)  # moderate duration weight (balances euro RMSE vs log Gaussianity)

    # Inner OOF log residuals for heteroscedastic sigma^2(x)
    oof_mu = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        M_itr, ec, es = _log_ridge_design(X_tr.iloc[itr])
        M_iva, _, _ = _log_ridge_design(X_tr.iloc[iva], ec, es)
        m = Ridge(alpha=alpha, solver="lsqr", tol=1e-7)
        m.fit(M_itr, log_y[itr], sample_weight=w_tr[itr])
        oof_mu[iva] = m.predict(M_iva)

    M_tr, ec, es = _log_ridge_design(X_tr)
    M_va, _, _ = _log_ridge_design(X_va, ec, es)
    m_full = Ridge(alpha=alpha, solver="lsqr", tol=1e-7)
    m_full.fit(M_tr, log_y, sample_weight=w_tr)
    mu_va = m_full.predict(M_va)

    s2_va = _fit_het_sigma2(X_tr, (log_y - oof_mu) ** 2, X_va)
    return np.maximum(np.exp(np.clip(mu_va + 0.5 * s2_va, 0.0, 9.2)), 0.0)


# ---------------------------------------------------------------------------
# 2. Heteroscedastic Log-Normal LightGBM (mu + sigma^2)
# ---------------------------------------------------------------------------

def fit_predict_lgb_lognorm_het(X_tr, y_tr, X_va, use_hte=True):
    log_y = np.log(np.maximum(y_tr, 1.0))
    w_tr = trees.night_scale(X_tr) ** 1.5  # tilts toward euro RMSE while keeping log-Gaussianity

    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    if use_hte:
        hte_tr, hte_va = _add_log_hte(X_tr, y_tr, X_va)
        for c in hte_tr.columns:
            tr[c] = hte_tr[c].to_numpy()
            va[c] = hte_va[c].to_numpy()

    # Inner OOF for heteroscedastic sigma^2(x)
    oof_mu = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m = LGBMRegressor(
            objective="regression", n_estimators=900, learning_rate=0.025,
            num_leaves=15, min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 101, n_jobs=2, verbose=-1,
        )
        m.fit(tr.iloc[itr], log_y[itr], sample_weight=w_tr[itr])
        oof_mu[iva] = m.predict(tr.iloc[iva])

    # Full 3-seed bag for mu_va
    mus = []
    for seed in (trees.RS + 110, trees.RS + 111, trees.RS + 112):
        m = LGBMRegressor(
            objective="regression", n_estimators=1100, learning_rate=0.025,
            num_leaves=15, min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        m.fit(tr, log_y, sample_weight=w_tr)
        mus.append(m.predict(va))
    mu_va = np.mean(mus, axis=0)

    s2_va = _fit_het_sigma2(X_tr, (log_y - oof_mu) ** 2, X_va)
    return np.maximum(np.exp(np.clip(mu_va + 0.5 * s2_va, 0.0, 9.2)), 0.0)


# ---------------------------------------------------------------------------
# 3. Heteroscedastic Log-Normal XGBoost (mu + sigma^2)
# ---------------------------------------------------------------------------

def fit_predict_xgb_lognorm_het(X_tr, y_tr, X_va):
    log_y = np.log(np.maximum(y_tr, 1.0))
    w_tr = trees.night_scale(X_tr) ** 1.5

    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    hte_tr, hte_va = _add_log_hte(X_tr, y_tr, X_va)
    for c in hte_tr.columns:
        tr[c] = hte_tr[c].to_numpy()
        va[c] = hte_va[c].to_numpy()

    oof_mu = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m = XGBRegressor(
            objective="reg:squarederror", enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=900, learning_rate=0.025, max_depth=4,
            min_child_weight=20, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=8.0, reg_alpha=0.5, random_state=trees.RS + 201, n_jobs=2,
        )
        m.fit(tr.iloc[itr], log_y[itr], sample_weight=w_tr[itr])
        oof_mu[iva] = m.predict(tr.iloc[iva])

    mus = []
    for seed in (trees.RS + 210, trees.RS + 211, trees.RS + 212):
        m = XGBRegressor(
            objective="reg:squarederror", enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1100, learning_rate=0.025, max_depth=4,
            min_child_weight=20, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=8.0, reg_alpha=0.5, random_state=seed, n_jobs=2,
        )
        m.fit(tr, log_y, sample_weight=w_tr)
        mus.append(m.predict(va))
    mu_va = np.mean(mus, axis=0)

    s2_va = _fit_het_sigma2(X_tr, (log_y - oof_mu) ** 2, X_va)
    return np.maximum(np.exp(np.clip(mu_va + 0.5 * s2_va, 0.0, 9.2)), 0.0)


# ---------------------------------------------------------------------------
# 4. CatBoost RMSEWithUncertainty in log(y) space (joint mu + sigma^2)
# ---------------------------------------------------------------------------

def fit_predict_cat_lognorm_unc(X_tr, y_tr, X_va):
    log_y = np.log(np.maximum(y_tr, 1.0))
    w_tr = trees.night_scale(X_tr) ** 1.5

    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)

    preds = []
    for seed in (trees.RS + 310, trees.RS + 311):
        m = CatBoostRegressor(
            loss_function="RMSEWithUncertainty", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=8, verbose=0,
        )
        m.fit(tr_c, log_y, cat_features=cat_cols, sample_weight=w_tr)
        out = m.predict(va_c)  # shape (N, 2): [mean, variance]
        mu = out[:, 0]
        var = np.clip(out[:, 1], 0.005, 0.25)
        preds.append(np.exp(np.clip(mu + 0.5 * var, 0.0, 9.2)))
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 5. CatBoost MultiQuantile -> Integrated Conditional Expectation
# ---------------------------------------------------------------------------

def fit_predict_cat_multiq_mean(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    qs = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]
    q_str = ",".join(f"{q:.2f}" for q in qs)
    # Midpoint integration weights summing to 1.0
    w_q = np.array([0.10, 0.10, 0.10, 0.125, 0.15, 0.125, 0.10, 0.10, 0.10])

    preds = []
    for seed in (trees.RS + 410, trees.RS + 411):
        m = CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={q_str}", iterations=2000, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=8, verbose=0,
        )
        m.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        q_preds = m.predict(va_c)  # (N, 9)
        mean_rate = q_preds @ w_q
        preds.append(mean_rate * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


REGISTRY = {
    "ridge_log_het": fit_predict_ridge_log_het,
    "lgb_lognorm_het": fit_predict_lgb_lognorm_het,
    "lgb_lognorm_zero_te": lambda Xtr, ytr, Xva: fit_predict_lgb_lognorm_het(Xtr, ytr, Xva, use_hte=False),
    "xgb_lognorm_het": fit_predict_xgb_lognorm_het,
    "cat_lognorm_unc": fit_predict_cat_lognorm_unc,
    "cat_multiq_mean": fit_predict_cat_multiq_mean,
}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "screen"
    names = sys.argv[2:] if len(sys.argv) > 2 else list(REGISTRY.keys())
    if mode == "screen":
        X, y, groups, is_lock = prepare._split()
        Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]
        long_m = (~Xd["PAISDEST"].isin(["España", "Resto de Europa"])) & (Xd["NPERNOC"] >= 14)
        for name in names:
            t0 = time.time()
            oof = np.empty(len(yd), dtype=float)
            sc = []
            for tr, va in prepare._folds(gd, 0):
                p = prepare._check(REGISTRY[name](Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
                oof[va] = p
                sc.append(prepare.rmse(yd[va], p))
            print(f"{name:22s} r0: mean={np.mean(sc):.2f} long71={prepare.rmse(yd[long_m], oof[long_m]):.1f} max={oof.max():.1f} ({time.time()-t0:.1f}s)", flush=True)
    else:
        for name in names:
            s7.eval_20f(name, REGISTRY[name], save_cache=True)
