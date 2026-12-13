"""Overnight modeling & evaluation lab for ETR Travel Spending Prediction.

Strictly uses the 4,823 grouped dev rows from prepare.py (lockbox untouched).
Caches out-of-fold predictions per (model, repeat) in autoresearch/cache/lab/
so all paired comparisons, subgroup diagnostics, and blending/stacking tests
run reproducibly and fast.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import VotingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cat
import cost_offset
import fixed_nightly
import prepare
import trees
import xgb
from feature_ablation import changed_cost, payer_duration_design
from geo import dist_km
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

LAB_CACHE = Path(__file__).resolve().parent / "cache" / "lab"
LAB_CACHE.mkdir(parents=True, exist_ok=True)


def get_dev():
    X, y, groups, is_lock = prepare._split()
    return X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]


def score_oof(y, groups, oof_by_repeat, repeats=(0, 1, 2)):
    """Compute exact prepare.py mean fold RMSE, fold SD, pooled RMSE, and subgroup RMSEs."""
    fold_rmses = []
    rep_means = []
    sq_all = []
    for r in repeats:
        p = oof_by_repeat[r]
        r_folds = []
        for _, va in prepare._folds(groups, r):
            r_folds.append(prepare.rmse(y[va], p[va]))
        fold_rmses.extend(r_folds)
        rep_means.append(float(np.mean(r_folds)))
        sq_all.append((y - p) ** 2)
    fold_rmses = np.array(fold_rmses)
    sq_mean = np.mean(sq_all, axis=0)
    pooled = float(np.sqrt(np.mean(sq_mean)))
    return {
        "mean_fold": float(fold_rmses.mean()),
        "fold_sd": float(fold_rmses.std(ddof=1)),
        "pooled": pooled,
        "rep_means": rep_means,
        "sq_mean": sq_mean,
    }


def paired_bootstrap_ci(y, groups, sq_base, sq_cand, n_boot=2000, seed=2026):
    """Group-level paired bootstrap 95% CI for pooled RMSE(cand) - RMSE(base)."""
    uniq = np.unique(groups)
    # Map each group to its row indices
    g_to_idx = {}
    for i, g in enumerate(groups):
        g_to_idx.setdefault(g, []).append(i)
    g_sum_b = np.array([sq_base[g_to_idx[g]].sum() for g in uniq])
    g_sum_c = np.array([sq_cand[g_to_idx[g]].sum() for g in uniq])
    g_cnt = np.array([len(g_to_idx[g]) for g in uniq], dtype=float)
    rng = np.random.default_rng(seed)
    n_g = len(uniq)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        tot = g_cnt[idx].sum()
        rb = np.sqrt(g_sum_b[idx].sum() / tot)
        rc = np.sqrt(g_sum_c[idx].sum() / tot)
        deltas[i] = rc - rb
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def subgroup_rmses(X, sq_mean):
    lodging = fixed_nightly.lodging_disagrees(X).to_numpy()
    long_ext = (X["NPERNOC"].gt(14) & ~X["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy()
    return float(np.sqrt(sq_mean[lodging].mean())), float(np.sqrt(sq_mean[long_ext].mean()))


# ==============================================================================
# Shared Priors (strictly fitted inside each training fold)
# ==============================================================================

def fit_payer_prior(train, target):
    """Exact payer_duration Poisson prior from feature_ablation.py."""
    design_fn = payer_duration_design(cost_offset.design)
    train_cats = cost_offset.trip_categories(train)
    fixed = OneHotEncoder(handle_unknown="ignore").fit(train_cats)
    slopes = OneHotEncoder(handle_unknown="ignore").fit(train_cats[cost_offset.SLOPES])
    scale = trees.night_scale(train)
    model = PoissonRegressor(alpha=0.003, max_iter=2000, tol=1e-6)
    model.fit(design_fn(train, train_cats, fixed, slopes), target / (200 * scale), sample_weight=scale**2)
    return model, fixed, slopes, design_fn


def predict_payer_prior(prior, val):
    model, fixed, slopes, design_fn = prior
    feats = design_fn(val, cost_offset.trip_categories(val), fixed, slopes)
    return np.maximum(model.predict(feats) * 200 * trees.night_scale(val), 1.0)


def crossfit_payer_prior(train, target):
    """5-fold grouped inner OOF predictions of the payer Poisson prior + full fit."""
    oof = np.empty(len(target), dtype=float)
    groups = prepare.make_groups(train)
    for tr, va in prepare._folds(groups, 0):
        oof[va] = predict_payer_prior(fit_payer_prior(train.iloc[tr], target[tr]), train.iloc[va])
    full_prior = fit_payer_prior(train, target)
    return oof, full_prior


# Enhanced domain features for v2 prior and boosters
INGR_MAP = {
    "Hasta 999 euros": 750.0,
    "De 1000 a 1499 euros": 1250.0,
    "De 1500 a 2499 euros": 2000.0,
    "De 2500 a 3499 euros": 3000.0,
    "De 3500 a 4999 euros": 4250.0,
    "5000 euros o más": 6000.0,
}
STARS_MAP = {
    "1 estrella": 1.0, "2 estrellas": 2.0, "3 estrellas": 3.0,
    "4 estrellas": 4.0, "5 estrellas": 5.0,
}
ANT_MAP = {
    "En el mismo día": 0.0, "de 2 a 7 días": 4.0, "de 8 a 15 días": 11.0,
    "de 16 a 30 días": 23.0, "de 31 a 90 días": 60.0, "Más de 3 meses": 120.0,
}
ISLAND_PROVS = {"Balears (Illes)", "Palmas (Las)", "Santa Cruz de Tenerife", "Ceuta", "Melilla"}
ISLAND_CCAA = {4, 5, 18, 19}


def add_domain_features(X):
    """Clean domain-derived numeric & structural features (zero target leakage)."""
    df = X.copy()
    paid_aloja = (df["GASTO_ALOJA"].eq("Sí") | df["PAQ_ALOJA"].eq("Sí")).astype(float)
    paid_trans = (df["GASTO_TRANS"].eq("Sí") | df["PAQ_TRANSP"].eq("Sí")).astype(float)
    paid_food = (df["GASTO_BAREST"].eq("Sí") | df["PAQ_COMBEB"].eq("Sí")).astype(float)
    paid_act = (df["GASTO_ACT"].eq("Sí") | df["PAQ_ACT"].eq("Sí")).astype(float)
    gasto_cols = [c for c in df.columns if c.startswith("GASTO_")]
    n_gasto = df[gasto_cols].eq("Sí").sum(axis=1).astype(float)
    emp_pays = (
        df["PAGO_ALOJA"].isin(["Empresa", "Empresa e informante"])
        | df["PAGO_TRANS"].isin(["Empresa", "Empresa e informante"])
        | df["PAGO_MANUT"].isin(["Empresa", "Empresa e informante"])
    ).astype(float)
    n = df["NPERNOC"].to_numpy(float)
    d = dist_km(df)
    ingr = df["INGR_HOG"].map(INGR_MAP).to_numpy(float)
    miemv = np.maximum(df["MIEMV"].to_numpy(float), 1.0)

    df["PAID_ALOJA"] = paid_aloja
    df["PAID_TRANS"] = paid_trans
    df["PAID_FOOD"] = paid_food
    df["N_GASTO_YES"] = n_gasto
    df["EMP_PAYS_ANY"] = emp_pays
    df["NIGHTS_X_PAID_ALOJA"] = np.sqrt(n + 1.0) * paid_aloja
    df["LOG_DIST_X_PAID_TRANS"] = np.log1p(np.nan_to_num(d, nan=0.0)) * paid_trans
    df["INGR_NUM"] = ingr
    df["INGR_PER_MEMBER"] = ingr / miemv
    df["STARS_NUM"] = df["NESTR_PPAL"].map(STARS_MAP).to_numpy(float)
    df["ANT_ALOJA_DAYS"] = df["ANT_ALOJA"].map(ANT_MAP).to_numpy(float)
    df["ANT_TRANSP_DAYS"] = df["ANT_TRANSP"].map(ANT_MAP).to_numpy(float)
    df["DEST_IS_ISLAND"] = df["PROVDEST"].isin(ISLAND_PROVS).astype(float)
    df["ORIG_IS_ISLAND"] = df["CCAA_RESIDENCIA"].isin(ISLAND_CCAA).astype(float)
    return df


def cat_prepare(X_train, X_val, extra_domain=False):
    train, val = trees.fold_features(X_train, X_val)
    if extra_domain:
        d_tr, d_va = add_domain_features(X_train), add_domain_features(X_val)
        new_cols = [c for c in d_tr.columns if c not in X_train.columns]
        for c in new_cols:
            train[c] = d_tr[c].to_numpy()
            val[c] = d_va[c].to_numpy()
    cats = list(train.select_dtypes("category").columns)
    for frame in (train, val):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)
    return train, val, cats


# ==============================================================================
# Individual Models
# ==============================================================================

def m_base_payer_cost(X_tr, y_tr, X_va):
    return changed_cost(X_tr, y_tr, X_va, prepare.make_groups(X_tr), "payer_duration")


def m_base_xgb(X_tr, y_tr, X_va):
    return xgb.fit_predict(X_tr, y_tr, X_va)


def m_base_cat_tw(X_tr, y_tr, X_va):
    with patch.dict(cat.CAT, loss_function="Tweedie:variance_power=1.5"):
        return cat.fit_predict(X_tr, y_tr, X_va)


def m_base_cat_rmse(X_tr, y_tr, X_va):
    with patch.dict(cat.CAT, loss_function="RMSE"):
        return cat.fit_predict(X_tr, y_tr, X_va)


def m_base_selective_nightly(X_tr, y_tr, X_va):
    return fixed_nightly.nightly_member(X_tr, y_tr, X_va, "selective")


# --- Wave 1: Prior-corrected CatBoost & XGBoost ---

def m_cat_cost_tw(X_tr, y_tr, X_va):
    """CatBoost Tweedie 1.5 learning multiplicative ratio y / payer_prior."""
    oof_c, prior = crossfit_payer_prior(X_tr, y_tr)
    val_c = predict_payer_prior(prior, X_va)
    train, val, cats = cat_prepare(X_tr, X_va)
    w = np.sqrt(oof_c)
    w = w / w.mean()
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5",
            iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, y_tr / oof_c, sample_weight=w, cat_features=cats)
        preds.append(model.predict(val))
    return np.maximum(val_c * np.mean(preds, axis=0), 0.0)


def m_cat_cost_rmse(X_tr, y_tr, X_va):
    """CatBoost RMSE learning multiplicative ratio y / payer_prior with exact euro weights c^2."""
    oof_c, prior = crossfit_payer_prior(X_tr, y_tr)
    val_c = predict_payer_prior(prior, X_va)
    train, val, cats = cat_prepare(X_tr, X_va)
    w = (oof_c / oof_c.mean()) ** 2
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=8.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, y_tr / oof_c, sample_weight=w, cat_features=cats)
        preds.append(model.predict(val))
    return np.maximum(val_c * np.mean(preds, axis=0), 0.0)


def m_cat_cost_resid(X_tr, y_tr, X_va):
    """CatBoost RMSE learning additive residual (y - payer_prior) / scale with euro weights scale^2."""
    oof_c, prior = crossfit_payer_prior(X_tr, y_tr)
    val_c = predict_payer_prior(prior, X_va)
    train, val, cats = cat_prepare(X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, (y_tr - oof_c) / s_tr, sample_weight=w, cat_features=cats)
        preds.append(model.predict(val))
    return np.maximum(val_c + np.mean(preds, axis=0) * s_va, 0.0)


def m_xgb_cost_tw(X_tr, y_tr, X_va):
    """XGBoost Tweedie 1.5 learning multiplicative ratio y / payer_prior with normalized weights."""
    oof_c, prior = crossfit_payer_prior(X_tr, y_tr)
    val_c = predict_payer_prior(prior, X_va)
    train, val = trees.booster_features(X_tr, X_va)
    w = np.sqrt(oof_c)
    w = w / w.mean()
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.5,
            n_estimators=1400, learning_rate=0.015, max_depth=4,
            min_child_weight=5.0, reg_lambda=10.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 100 * b,
        )
        model.fit(train, y_tr / oof_c, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(val))
    return np.maximum(val_c * np.mean(preds, axis=0), 0.0)


def m_xgb_norm_tw(X_tr, y_tr, X_va):
    """XGBoost Tweedie 1.7 on y/scale with properly normalized sample_weight and tuned reg."""
    train, val = trees.booster_features(X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.6,
            n_estimators=1800, learning_rate=0.015, max_depth=4,
            min_child_weight=1.0, reg_lambda=5.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 100 * b,
        )
        model.fit(train, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(val))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def m_cat_tw_domain(X_tr, y_tr, X_va):
    """CatBoost Tweedie 1.5 with domain features + 2-seed bagging."""
    train, val, cats = cat_prepare(X_tr, X_va, extra_domain=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5",
            iterations=1800, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, y_tr / s_tr, sample_weight=s_tr**2, cat_features=cats)
        preds.append(model.predict(val))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def m_cat_rmse_domain(X_tr, y_tr, X_va):
    """CatBoost RMSE with domain features + 2-seed bagging."""
    train, val, cats = cat_prepare(X_tr, X_va, extra_domain=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1800, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, y_tr / s_tr, sample_weight=s_tr**2, cat_features=cats)
        preds.append(model.predict(val))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def m_poisson_kernel(X_tr, y_tr, X_va):
    """Non-tree diverse member: Poisson log-link on RBF trip-similarity kernel + linear prior."""
    c_tr = cost_offset.trip_categories(X_tr)
    c_va = cost_offset.trip_categories(X_va)
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    Z_tr = ohe.fit_transform(c_tr)
    Z_va = ohe.transform(c_va)

    def num_block(df):
        n = df["NPERNOC"].to_numpy(float)
        d = np.nan_to_num(dist_km(df), nan=0.0)
        return np.column_stack([
            np.log1p(n), np.sqrt(n), np.log1p(d / 250.0),
            df["EDAD"].fillna(45.0).to_numpy(float) / 50.0,
            df["MIEMV"].fillna(2.0).to_numpy(float),
        ])

    sc = StandardScaler()
    N_tr = sc.fit_transform(num_block(X_tr))
    N_va = sc.transform(num_block(X_va))
    # Weighted dense/sparse features for RBF kernel
    X_k_tr = hstack([Z_tr, csr_matrix(N_tr * 1.5)], format="csr")
    X_k_va = hstack([Z_va, csr_matrix(N_va * 1.5)], format="csr")
    K_tr = rbf_kernel(X_k_tr, X_k_tr, gamma=0.02)
    K_va = rbf_kernel(X_k_va, X_k_tr, gamma=0.02)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    model = PoissonRegressor(alpha=0.005, max_iter=2000, tol=1e-6)
    model.fit(K_tr, y_tr / (200.0 * s_tr), sample_weight=s_tr**2)
    return np.maximum(model.predict(K_va) * 200.0 * s_va, 0.0)


def m_cat_nightly_resid(X_tr, y_tr, X_va):
    """CatBoost RMSE learning additive residual over cross-fitted fixed+nightly Ridge prior (+ selective rule)."""
    oof_c = np.empty(len(X_tr), dtype=float)
    for tr, va in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[va] = fixed_nightly.predict_components(X_tr.iloc[tr], y_tr[tr], X_tr.iloc[va], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")
    train, val, cats = cat_prepare(X_tr, X_va)
    train["EXPECTED_COST"] = oof_c
    val["EXPECTED_COST"] = plain_va
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(train, (y_tr - oof_c) / s_tr, sample_weight=w, cat_features=cats)
        preds.append(model.predict(val))
    corrected = np.maximum(plain_va + np.mean(preds, axis=0) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)


def m_xgb_nightly_resid(X_tr, y_tr, X_va):
    """XGBoost RMSE learning additive residual over cross-fitted fixed+nightly Ridge prior (+ selective rule)."""
    oof_c = np.empty(len(X_tr), dtype=float)
    for tr, va in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[va] = fixed_nightly.predict_components(X_tr.iloc[tr], y_tr[tr], X_tr.iloc[va], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")
    train, val = trees.booster_features(X_tr, X_va)
    train["EXPECTED_COST"] = oof_c
    val["EXPECTED_COST"] = plain_va
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=1200, learning_rate=0.015, max_depth=4,
            min_child_weight=5.0, reg_lambda=10.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 100 * b,
        )
        model.fit(train, (y_tr - oof_c) / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(val))
    corrected = np.maximum(plain_va + np.mean(preds, axis=0) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)


def m_poly_krr(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_poly_krr(X_tr, y_tr, X_va)


def m_poisson_poly_kernel(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_poisson_poly_kernel(X_tr, y_tr, X_va)


def m_et_nightly_resid(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_et_nightly_resid(X_tr, y_tr, X_va)


def m_lgb_te_tweedie(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_lgb_te_tweedie(X_tr, y_tr, X_va)


def m_poly_krr_v2(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_poly_krr_v2(X_tr, y_tr, X_va, degree=2, alpha=0.35)


def m_poly_krr_deg3(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_poly_krr_v2(X_tr, y_tr, X_va, degree=3, alpha=1.5)


def m_lgb_te_nightly(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_lgb_te_nightly(X_tr, y_tr, X_va)


def m_lgb_te_payer(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_lgb_te_payer(X_tr, y_tr, X_va)


def m_lgb_te_rmse(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_lgb_te_rmse(X_tr, y_tr, X_va)


def m_xgb_te_tweedie(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_xgb_te_tweedie(X_tr, y_tr, X_va)


def m_hgb_te_gamma(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_hgb_te_gamma(X_tr, y_tr, X_va)


def m_lgb_te_payer_v2(X_tr, y_tr, X_va):
    import diverse_models
    return diverse_models.fit_predict_lgb_te_payer_v2(X_tr, y_tr, X_va)


def m_lgb_te_nightly_v2(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_lgb_te_nightly_v2(X_tr, y_tr, X_va)


def m_lgb_te_tw12(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_lgb_te_tw12(X_tr, y_tr, X_va)


def m_lgb_te_dart(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_lgb_te_dart(X_tr, y_tr, X_va)


def m_cat_te_tw(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_cat_te_tw(X_tr, y_tr, X_va)


def m_cat_te_rmse(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_cat_te_rmse(X_tr, y_tr, X_va)


def m_cat_te_nightly_resid(X_tr, y_tr, X_va):
    import wave4_models
    return wave4_models.fit_predict_cat_te_nightly_resid(X_tr, y_tr, X_va)


def m_lgb_hte_tweedie(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_lgb_hte_tweedie(X_tr, y_tr, X_va)


def m_lgb_hte_payer_v2(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_lgb_hte_payer_v2(X_tr, y_tr, X_va)


def m_cat_hte_tw(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_cat_hte_tw(X_tr, y_tr, X_va)


def m_cat_hte_rmse(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_cat_hte_rmse(X_tr, y_tr, X_va)


def m_xgb_hte_tweedie(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_xgb_hte_tweedie(X_tr, y_tr, X_va)


def m_lgb_hte_nightly(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_lgb_hte_nightly(X_tr, y_tr, X_va)


def m_hgb_hte_gamma(X_tr, y_tr, X_va):
    import wave5_hte
    return wave5_hte.fit_predict_hgb_hte_gamma(X_tr, y_tr, X_va)


MODELS = {
    "base_payer_cost": m_base_payer_cost,
    "base_xgb": m_base_xgb,
    "base_cat_tw": m_base_cat_tw,
    "base_cat_rmse": m_base_cat_rmse,
    "base_selective_nightly": m_base_selective_nightly,
    "cat_cost_tw": m_cat_cost_tw,
    "cat_cost_rmse": m_cat_cost_rmse,
    "cat_cost_resid": m_cat_cost_resid,
    "cat_nightly_resid": m_cat_nightly_resid,
    "xgb_nightly_resid": m_xgb_nightly_resid,
    "xgb_cost_tw": m_xgb_cost_tw,
    "xgb_norm_tw": m_xgb_norm_tw,
    "cat_tw_domain": m_cat_tw_domain,
    "cat_rmse_domain": m_cat_rmse_domain,
    "poisson_kernel": m_poisson_kernel,
    "poly_krr": m_poly_krr,
    "poly_krr_v2": m_poly_krr_v2,
    "poly_krr_deg3": m_poly_krr_deg3,
    "poisson_poly_kernel": m_poisson_poly_kernel,
    "et_nightly_resid": m_et_nightly_resid,
    "lgb_te_tweedie": m_lgb_te_tweedie,
    "lgb_te_nightly": m_lgb_te_nightly,
    "lgb_te_payer": m_lgb_te_payer,
    "lgb_te_rmse": m_lgb_te_rmse,
    "xgb_te_tweedie": m_xgb_te_tweedie,
    "hgb_te_gamma": m_hgb_te_gamma,
    "lgb_te_payer_v2": m_lgb_te_payer_v2,
    "lgb_te_nightly_v2": m_lgb_te_nightly_v2,
    "lgb_te_tw12": m_lgb_te_tw12,
    "lgb_te_dart": m_lgb_te_dart,
    "cat_te_tw": m_cat_te_tw,
    "cat_te_rmse": m_cat_te_rmse,
    "cat_te_nightly_resid": m_cat_te_nightly_resid,
    "lgb_hte_tweedie": m_lgb_hte_tweedie,
    "lgb_hte_payer_v2": m_lgb_hte_payer_v2,
    "cat_hte_tw": m_cat_hte_tw,
    "cat_hte_rmse": m_cat_hte_rmse,
    "xgb_hte_tweedie": m_xgb_hte_tweedie,
    "lgb_hte_nightly": m_lgb_hte_nightly,
    "hgb_hte_gamma": m_hgb_hte_gamma,
}


def run_model(name, repeats=(0, 1, 2), force=False):
    Xd, yd, gd = get_dev()
    fn = MODELS[name]
    oof_by_rep = {}
    t0 = time.time()
    for r in repeats:
        cache_path = LAB_CACHE / f"{name}_r{r}.npy"
        if cache_path.exists() and not force:
            oof_by_rep[r] = np.load(cache_path)
            continue
        oof = np.empty(len(yd), dtype=float)
        for fold_idx, (tr, va) in enumerate(prepare._folds(gd, r)):
            p = prepare._check(fn(Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
            oof[va] = p
        np.save(cache_path, oof)
        oof_by_rep[r] = oof
    res = score_oof(yd, gd, oof_by_rep, repeats)
    l_rmse, long_rmse = subgroup_rmses(Xd, res["sq_mean"])
    print(
        f"[{name:24s}] mean={res['mean_fold']:.2f} +/- {res['fold_sd']:.2f} | "
        f"pooled={res['pooled']:.2f} | reps={[round(x,2) for x in res['rep_means']]} | "
        f"lodg={l_rmse:.2f} | long={long_rmse:.2f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return oof_by_rep, res


def eval_blend(label, weights_dict, repeats=(0, 1, 2), baseline_sq=None):
    Xd, yd, gd = get_dev()
    oof_by_rep = {}
    for r in repeats:
        p = np.zeros(len(yd), dtype=float)
        for name, w in weights_dict.items():
            p += w * np.load(LAB_CACHE / f"{name}_r{r}.npy")
        oof_by_rep[r] = np.maximum(p, 0.0)
    res = score_oof(yd, gd, oof_by_rep, repeats)
    l_rmse, long_rmse = subgroup_rmses(Xd, res["sq_mean"])
    ci_str = ""
    if baseline_sq is not None:
        lo, hi = paired_bootstrap_ci(yd, gd, baseline_sq, res["sq_mean"])
        delta = res["pooled"] - float(np.sqrt(np.mean(baseline_sq)))
        ci_str = f" | d_pool={delta:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    print(
        f"BLEND [{label:30s}] mean={res['mean_fold']:.2f} +/- {res['fold_sd']:.2f} | "
        f"pooled={res['pooled']:.2f} | reps={[round(x,2) for x in res['rep_means']]} | "
        f"lodg={l_rmse:.2f} | long={long_rmse:.2f}{ci_str}",
        flush=True,
    )
    return oof_by_rep, res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    parser.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--blend-only", action="store_true")
    args = parser.parse_args()

    if not args.blend_only:
        for name in args.models:
            run_model(name, repeats=args.repeats, force=args.force)

    # Check if baseline components exist for requested repeats
    base_names = ["base_payer_cost", "base_xgb", "base_cat_tw", "base_cat_rmse", "base_selective_nightly"]
    if all((LAB_CACHE / f"{n}_r{r}.npy").exists() for n in base_names for r in args.repeats):
        print("\n=== PAIRED BLEND COMPARISONS ===", flush=True)
        base_w = {
            "base_payer_cost": 0.8 * 1.02 * 0.25,
            "base_xgb": 0.8 * 1.02 * 0.25,
            "base_cat_tw": 0.8 * 1.02 * 0.25,
            "base_cat_rmse": 0.8 * 1.02 * 0.25,
            "base_selective_nightly": 0.2,
        }
        _, base_res = eval_blend("frozen_selective_nightly", base_w, args.repeats)
        bsq = base_res["sq_mean"]

        # Test individual swaps / additions
        for cand in args.models:
            if cand in base_names:
                continue
            if not all((LAB_CACHE / f"{cand}_r{r}.npy").exists() for r in args.repeats):
                continue
            # Add at 15% weight
            w15 = {k: v * 0.85 for k, v in base_w.items()}
            w15[cand] = 0.15
            eval_blend(f"base*0.85 + 0.15*{cand}", w15, args.repeats, bsq)


if __name__ == "__main__":
    main()
