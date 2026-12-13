"""Wave 4 models:
2. lgb_te_nightly_v2: Enhanced fixed+nightly Ridge prior (two duration bases + extra spend/geo terms) + TE LightGBM
3. lgb_te_tw12: LightGBM Tweedie p=1.2 (heavier tail weighting closer to euro RMSE) + grouped OOF TE
4. lgb_te_dart: LightGBM DART (tree dropout) on y/scale + grouped OOF TE
5. cat_te_tw: CatBoost Tweedie 1.5 with grouped OOF TE + 2-seed bagging
6. cat_te_rmse: CatBoost RMSE with grouped OOF TE + 2-seed bagging
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import hstack
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.preprocessing import OneHotEncoder

import cost_offset
import diverse_models
import fixed_nightly
import prepare
import trees
from geo import dist_km


# ==============================================================================
# Enhanced Poisson payer_v2 prior helper
# ==============================================================================

def _cats_v2(trips):
    c = cost_offset.trip_categories(trips)
    c["PAIS_STARS"] = c["PAISDEST"] + "|" + c["NESTR_PPAL"]
    c["PAIS_TIPO"] = c["PAISDEST"] + "|" + c["TIPOVIAJ"]
    c["ALOJA_TIPO"] = c["ALOJAPRIN"] + "|" + c["TIPOVIAJ"]
    c["PAID_ALOJA"] = (trips["GASTO_ALOJA"].eq("Sí") | trips["PAQ_ALOJA"].eq("Sí")).astype(str)
    c["PAID_TRANS"] = (trips["GASTO_TRANS"].eq("Sí") | trips["PAQ_TRANSP"].eq("Sí")).astype(str)
    c["PAIS_PAID_A"] = c["PAISDEST"] + "|" + c["PAID_ALOJA"]
    return c


def _design_v2(trips, cats, fixed, slopes):
    base = cost_offset.design(trips, cats, fixed, slopes)
    payment = np.column_stack([
        trips["PAQ_ALOJA"].eq("Sí"),
        trips["PAGO_ALOJA"].isin(["Empresa", "Empresa e informante"]),
        trips["PAGO_ALOJA"].eq("Informante"),
    ])
    duration = np.log((trips["NPERNOC"].to_numpy(float)[:, None] + 1) / 6)
    return hstack([base, payment * duration], format="csr")


def fit_payer_v2_prior(train, target):
    tc = _cats_v2(train)
    fixed = OneHotEncoder(handle_unknown="ignore").fit(tc)
    slopes = OneHotEncoder(handle_unknown="ignore").fit(tc[cost_offset.SLOPES])
    scale = trees.night_scale(train)
    model = PoissonRegressor(alpha=0.004, max_iter=2000, tol=1e-6)
    model.fit(_design_v2(train, tc, fixed, slopes), target / (200.0 * scale), sample_weight=scale**2)
    return model, fixed, slopes


def predict_payer_v2_prior(prior, val):
    model, fixed, slopes = prior
    return np.maximum(model.predict(_design_v2(val, _cats_v2(val), fixed, slopes)) * 200.0 * trees.night_scale(val), 1.0)


def crossfit_payer_v2_prior(train, target):
    oof = np.empty(len(target), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(train), 0):
        oof[iva] = predict_payer_v2_prior(fit_payer_v2_prior(train.iloc[itr], target[itr]), train.iloc[iva])
    return oof, fit_payer_v2_prior(train, target)


# ==============================================================================
# 2. Enhanced Fixed+Nightly v2 Ridge Prior + TE LightGBM
# ==============================================================================

def _cost_features_v2(trips):
    categories = cost_offset.trip_categories(trips)
    fixed = categories[[
        "PAISDEST", "TRANSPRIN", "PAISDEST_TRANSPRIN", "route_booking",
        "route_payer", "PAQUETE", "LOW_COST", "GASTO_BIENDUR", "GASTO_TRANS",
        "CCAA_RESIDENCIA", "CCAADEST",
    ]]
    nightly = categories[[
        "PAISDEST", "ALOJAPRIN", "lodging", "PAISDEST_lodging",
        "PAQUETE", "PAGO_ALOJA", "TIPOVIAJ", "NESTR_PPAL", "GASTO_BAREST",
        "GASTO_ACT", "GASTO_RESTO", "INGR_HOG",
    ]].copy()
    nightly["PAIS_STARS"] = categories["PAISDEST"] + "|" + categories["NESTR_PPAL"]
    return fixed, nightly


def _cost_matrix_v2(trips, route, lodging, fixed, nightly):
    n = trips["NPERNOC"].to_numpy(float)[:, None]
    exp_sqrt = (n / 5.0) ** 0.5
    exp_log = np.log1p(n) / 2.0
    km = np.nan_to_num(dist_km(trips))[:, None] / 500.0
    return hstack([
        fixed.transform(route),
        km,
        nightly.transform(lodging).multiply(exp_sqrt),
        exp_sqrt,
        exp_log,
    ], format="csr")


def _predict_components_v2(train, target, val):
    route, lodging = _cost_features_v2(train)
    fixed = OneHotEncoder(handle_unknown="ignore").fit(route)
    nightly = OneHotEncoder(handle_unknown="ignore").fit(lodging)
    model = Ridge(alpha=15.0, solver="lsqr", tol=1e-7)
    model.fit(_cost_matrix_v2(train, route, lodging, fixed, nightly), target)
    return np.maximum(model.predict(_cost_matrix_v2(val, *_cost_features_v2(val), fixed, nightly)), 0.0)


def fit_predict_lgb_te_nightly_v2(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _predict_components_v2(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva])
    plain_va = _predict_components_v2(X_tr, y_tr, X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = diverse_models._add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = plain_va
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=1000, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    corrected = np.maximum(plain_va + np.mean(preds, axis=0) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)


# ==============================================================================
# 3 & 4. LightGBM Tweedie p=1.2 and LightGBM DART + Grouped OOF TE
# ==============================================================================

def fit_predict_lgb_te_tw12(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = diverse_models._add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.2,
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_lgb_te_dart(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = diverse_models._add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1):
        model = LGBMRegressor(
            boosting_type="dart", objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=800, learning_rate=0.05, num_leaves=15, drop_rate=0.1,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


# ==============================================================================
# 5 & 6. CatBoost with Grouped OOF Target Encoding + 2-Seed Bagging
# ==============================================================================

def _fit_predict_cat_te(X_tr, y_tr, X_va, loss_function):
    tr, va = trees.fold_features(X_tr, X_va)
    te_tr, te_va = diverse_models._add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    cats = list(tr.select_dtypes("category").columns)
    for frame in (tr, va):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function=loss_function,
            iterations=1800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2, cat_features=cats)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_cat_te_tw(X_tr, y_tr, X_va):
    return _fit_predict_cat_te(X_tr, y_tr, X_va, "Tweedie:variance_power=1.5")


def fit_predict_cat_te_rmse(X_tr, y_tr, X_va):
    return _fit_predict_cat_te(X_tr, y_tr, X_va, "RMSE")


def fit_predict_cat_te_nightly_resid(X_tr, y_tr, X_va):
    """CatBoost RMSE + Grouped OOF TE on additive fixed+nightly Ridge residual (+ selective rule)."""
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")

    tr, va = trees.fold_features(X_tr, X_va)
    te_tr, te_va = diverse_models._add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = plain_va
    cats = list(tr.select_dtypes("category").columns)
    for frame in (tr, va):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1600, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=w, cat_features=cats)
        preds.append(model.predict(va))
    corrected = np.maximum(plain_va + np.mean(preds, axis=0) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)
