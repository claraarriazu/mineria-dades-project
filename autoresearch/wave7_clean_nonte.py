"""Wave 7: Zero-TE, Physics-First Structural Prior + Domain-Engineered Models.

Motivation from CV-vs-LB audit:
  Every real Public LB gain came from clean physics/domain structure WITHOUT
  target encoding (DIST_KM: -2.25 EUR, payer_duration: -2.10 EUR, selective_nightly:
  -0.65 EUR -> 180.01 LB), whereas heavy TE/HTE models shrank extreme international
  trips toward parent means and degraded Public LB (180.01 -> 184.32).

This module builds a clean, ZERO-TE model family:
  1. Upgraded Poisson prior (`poisson_v3`): adds income x duration, solo-household
     paid lodging x duration, hotel stars x duration, and cruise/yacht/spending flags.
  2. Three diverse tree families correcting `poisson_v3`: LightGBM, CatBoost, XGBoost.
  3. Upgraded Fixed+Nightly Ridge prior (`nightly_v2`) + LightGBM & CatBoost residuals.
  4. Clean compact domain-feature upgrades of CatBoost Tweedie, CatBoost RMSE, XGBoost.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
from feature_ablation import payer_duration_design
from geo import dist_km


COMPACT_DOMAIN_COLS = [
    "INGR_MID",
    "INGR_PER_CAPITA",
    "IS_SOLO_HH",
    "SOLO_PAID_LODG",
    "PAID_LODG_NIGHTS",
    "STARS_NUM",
    "STARS_X_NIGHTS",
    "N_GASTO",
    "N_ACTI",
    "IS_ISLAND_DEST",
    "IS_CRUISE",
    "IS_YACHT",
]


def add_compact_domain(tr, va, X_tr, X_va):
    """Add compact, low-noise, zero-TE domain features."""
    d_tr = s7.domain_features(X_tr)[COMPACT_DOMAIN_COLS]
    d_va = s7.domain_features(X_va)[COMPACT_DOMAIN_COLS]
    tr = tr.copy()
    va = va.copy()
    for c in COMPACT_DOMAIN_COLS:
        tr[c] = d_tr[c].to_numpy()
        va[c] = d_va[c].to_numpy()
    return tr, va


# ---------------------------------------------------------------------------
# 1. Upgraded Poisson Prior v3 (clean, zero-TE, smooth tail extrapolation)
# ---------------------------------------------------------------------------

def _poisson_v3_extra_cats(df):
    cats = cost_offset.trip_categories(df)
    pais = cats["PAISDEST"]
    solo = (df["MIEMV"] == 1).astype(str)
    cats["PAIS_STARS"] = pais + "|" + cats["NESTR_PPAL"]
    cats["PAIS_INGR"] = pais + "|" + cats["INGR_HOG"]
    cats["SOLO_ALOJA"] = solo + "|" + cats["GASTO_ALOJA"]
    cats["IS_CRUISE"] = ((df["TRANSPRIN"] == "Crucero") | (df["ALOJAPRIN"] == "Crucero")).astype(str)
    cats["IS_YACHT"] = df["TRANSPRIN"].fillna("").str.startswith("Embarcación náutica").astype(str)
    return cats


_PAYER_DESIGN = payer_duration_design(cost_offset.design)


def _poisson_v3_design(df, cats, fixed_enc, slopes_enc):
    base_X = _PAYER_DESIGN(df, cats, fixed_enc, slopes_enc)
    dur = np.log((df["NPERNOC"].to_numpy(float)[:, None] + 1.0) / 6.0)
    high_inc = (df["INGR_HOG"] == "5000 euros o más").to_numpy(float)[:, None]
    low_inc = df["INGR_HOG"].isin(["Hasta 999 euros", "De 1000 a 1499 euros"]).to_numpy(float)[:, None]
    solo_paid = ((df["MIEMV"] == 1) & (df["GASTO_ALOJA"] == "Sí")).to_numpy(float)[:, None]
    stars5 = (df["NESTR_PPAL"] == "5 estrellas").to_numpy(float)[:, None]
    stars4 = (df["NESTR_PPAL"] == "4 estrellas").to_numpy(float)[:, None]
    n_gasto = (sum((df[c] == "Sí").to_numpy(float) for c in s7.GASTO_COLS) - 3.5)[:, None] / 2.0
    n_acti = (sum((df[c] == "Sí").to_numpy(float) for c in df.columns if c.startswith("ACTI_")))[:, None] / 5.0
    extra = csr_matrix(np.hstack([
        high_inc * dur,
        low_inc * dur,
        solo_paid * dur,
        stars5 * dur,
        stars4 * dur,
        n_gasto,
        n_acti,
    ]))
    return hstack([base_X, extra], format="csr")


def fit_poisson_v3(X_tr, y_tr, alpha=0.004):
    cats = _poisson_v3_extra_cats(X_tr)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(X_tr)
    model = PoissonRegressor(alpha=alpha, max_iter=2000, tol=1e-6)
    model.fit(_poisson_v3_design(X_tr, cats, fixed_enc, slopes_enc), y_tr / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def predict_poisson_v3(prior, df):
    model, fixed_enc, slopes_enc = prior
    cats = _poisson_v3_extra_cats(df)
    X_mat = _poisson_v3_design(df, cats, fixed_enc, slopes_enc)
    return np.maximum(model.predict(X_mat) * 200.0 * trees.night_scale(df), 10.0)


def oof_poisson_v3(X_tr, y_tr, X_va, alpha=0.004):
    oof = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        pr = fit_poisson_v3(X_tr.iloc[itr], y_tr[itr], alpha=alpha)
        oof[iva] = predict_poisson_v3(pr, X_tr.iloc[iva])
    pr_full = fit_poisson_v3(X_tr, y_tr, alpha=alpha)
    val = predict_poisson_v3(pr_full, X_va)
    return oof, val


# ---------------------------------------------------------------------------
# 2. Tree Correctors on Poisson v3 (ZERO TE: LightGBM, CatBoost, XGBoost)
# ---------------------------------------------------------------------------

def fit_predict_poisson_v3_lgb(X_tr, y_tr, X_va):
    oof_c, val_c = oof_poisson_v3(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1000, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _cat_clean_prep(tr, va):
    tr_c, va_c = tr.copy(), va.copy()
    cat_cols = list(tr_c.select_dtypes(include="category").columns)
    for c in cat_cols:
        tr_c[c] = tr_c[c].astype(object).fillna("NA").astype(str)
        va_c[c] = va_c[c].astype(object).fillna("NA").astype(str)
    return tr_c, va_c, cat_cols


def fit_predict_poisson_v3_cat(X_tr, y_tr, X_va):
    """CatBoost Tweedie correcting Poisson v3 prior (ZERO TE)."""
    oof_c, val_c = oof_poisson_v3(X_tr, y_tr, X_va)
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = _cat_clean_prep(tr, va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 100, trees.RS + 101):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=1800, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=seed, thread_count=4, verbose=0,
        )
        model.fit(tr_c, y_tr / oof_c, cat_features=cat_cols, sample_weight=w)
        preds.append(val_c * model.predict(va_c))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_poisson_v3_xgb(X_tr, y_tr, X_va):
    """XGBoost Tweedie correcting Poisson v3 prior (ZERO TE)."""
    oof_c, val_c = oof_poisson_v3(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 200, trees.RS + 201, trees.RS + 202):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.5,
            enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1000, learning_rate=0.025, max_depth=4,
            min_child_weight=20, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=8.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 3. Upgraded Fixed+Nightly v2 Prior + LightGBM & CatBoost Residuals (ZERO TE)
# ---------------------------------------------------------------------------

def _nightly_v2_features(trips):
    fixed, nightly = fixed_nightly.cost_features(trips)
    solo = (trips["MIEMV"] == 1).astype(str)
    market = np.where(trips["ALOJAPRIN"].isin(trees.NON_MARKET), "nonmarket", "market")
    fixed = fixed.assign(
        GASTO_TRANS=trips["GASTO_TRANS"].fillna("NA"),
        GASTO_ACT=trips["GASTO_ACT"].fillna("NA"),
        GASTO_PAQ=trips["GASTO_PAQ"].fillna("NA"),
        IS_CRUISE=((trips["TRANSPRIN"] == "Crucero") | (trips["ALOJAPRIN"] == "Crucero")).astype(str),
        IS_YACHT=trips["TRANSPRIN"].fillna("").str.startswith("Embarcación náutica").astype(str),
    )
    nightly = nightly.assign(
        INGR_HOG=trips["INGR_HOG"].fillna("NA"),
        INGR_MKT=trips["INGR_HOG"].fillna("NA") + "|" + market,
        SOLO_ALOJA=solo + "|" + trips["GASTO_ALOJA"].fillna("NA"),
        STARS_PAIS=trips["NESTR_PPAL"].fillna("NA") + "|" + trips["PAISDEST"].fillna("NA"),
    )
    return fixed, nightly


def _oof_nightly_v2(X_tr, y_tr, X_va):
    oof = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt", _nightly_v2_features)
    val = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt", _nightly_v2_features)
    return oof, val


def fit_predict_nightly_v2_lgb(X_tr, y_tr, X_va):
    oof_c, val_c = _oof_nightly_v2(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 300, trees.RS + 301, trees.RS + 302):
        model = LGBMRegressor(
            objective="regression", n_estimators=1000, learning_rate=0.025,
            num_leaves=15, min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_nightly_v2_cat(X_tr, y_tr, X_va):
    oof_c, val_c = _oof_nightly_v2(X_tr, y_tr, X_va)
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    tr_c, va_c, cat_cols = _cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 400, trees.RS + 401):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=1800, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=seed, thread_count=4, verbose=0,
        )
        model.fit(tr_c, (y_tr - oof_c) / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va_c) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


# ---------------------------------------------------------------------------
# 4. Clean ZERO-TE Domain-Enriched Direct Boosters (CatBoost & XGBoost)
# ---------------------------------------------------------------------------

def fit_predict_cat_clean_tw(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = _cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 500, trees.RS + 501):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_clean_rmse(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = _cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 600, trees.RS + 601):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_clean_tw(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = add_compact_domain(tr, va, X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 700, trees.RS + 701, trees.RS + 702):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.5,
            enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1200, learning_rate=0.025, max_depth=4,
            min_child_weight=20, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=8.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "poisson_v3_lgb": fit_predict_poisson_v3_lgb,
    "poisson_v3_cat": fit_predict_poisson_v3_cat,
    "poisson_v3_xgb": fit_predict_poisson_v3_xgb,
    "nightly_v2_lgb": fit_predict_nightly_v2_lgb,
    "nightly_v2_cat": fit_predict_nightly_v2_cat,
    "cat_clean_tw": fit_predict_cat_clean_tw,
    "cat_clean_rmse": fit_predict_cat_clean_rmse,
    "xgb_clean_tw": fit_predict_xgb_clean_tw,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
