"""Wave 8: Clean ZERO-TE Superstars (building on Wave 7 breakthroughs).

Wave 7 proved that ZERO-TE + compact domain features + Nightly v2 prior
crushes TE-heavy models on both CV and long trips:
  - `nightly_v2_lgb`: 163.08 (20f), 592.23 on 71 long trips (-55.6 EUR vs base_selective_nightly!)
  - `xgb_clean_tw`:   163.98 (20f), -4.60 EUR vs base_xgb and -3.59 EUR vs xgb_hte_tweedie!

Wave 8 completes the ZERO-TE model matrix across all 3 tree families + 3 paradigms:
  1. `lgb_clean_tw`:      Direct LightGBM Tweedie 1.5 + compact domain features (ZERO TE)
  2. `lgb_clean_rmse`:    Direct LightGBM RMSE + compact domain features (ZERO TE)
  3. `xgb_clean_rmse`:    Direct XGBoost RMSE + compact domain features (ZERO TE)
  4. `nightly_v2_xgb`:    XGBoost RMSE residual over Nightly v2 Ridge prior (ZERO TE)
  5. `payer_orig_xgb`:    XGBoost Tweedie ratio over proven `payer_duration` Poisson prior (ZERO TE)
  6. `payer_orig_lgb_dom`: LightGBM Tweedie ratio over proven `payer_duration` Poisson prior + compact domain features (ZERO TE)
  7. `hgb_clean_gamma`:   Sklearn HistGradientBoosting Gamma + compact domain features (ZERO TE)
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave7_clean_nonte as w7
from feature_ablation import payer_duration_design

_PAYER_DESIGN = payer_duration_design(cost_offset.design)


def _fit_payer_orig(X_tr, y_tr):
    cats = cost_offset.trip_categories(X_tr)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(X_tr)
    model = PoissonRegressor(alpha=0.003, max_iter=2000, tol=1e-6)
    model.fit(_PAYER_DESIGN(X_tr, cats, fixed_enc, slopes_enc), y_tr / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_orig(prior, df):
    model, fixed_enc, slopes_enc = prior
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(_PAYER_DESIGN(df, cats, fixed_enc, slopes_enc)) * 200.0 * trees.night_scale(df), 10.0)


def oof_payer_orig(X_tr, y_tr, X_va):
    oof = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof[iva] = _pred_payer_orig(_fit_payer_orig(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val = _pred_payer_orig(_fit_payer_orig(X_tr, y_tr), X_va)
    return oof, val


def fit_predict_lgb_clean_tw(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 10, trees.RS + 11, trees.RS + 12):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_clean_rmse(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 20, trees.RS + 21, trees.RS + 22):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_clean_rmse(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 30, trees.RS + 31, trees.RS + 32):
        model = XGBRegressor(
            objective="reg:squarederror",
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


def fit_predict_nightly_v2_xgb(X_tr, y_tr, X_va):
    oof_c, val_c = w7._oof_nightly_v2(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 40, trees.RS + 41, trees.RS + 42):
        model = XGBRegressor(
            objective="reg:squarederror",
            enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1000, learning_rate=0.025, max_depth=4,
            min_child_weight=20, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=8.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_payer_orig_lgb_dom(X_tr, y_tr, X_va):
    oof_c, val_c = oof_payer_orig(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 50, trees.RS + 51, trees.RS + 52):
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


def fit_predict_payer_orig_xgb(X_tr, y_tr, X_va):
    oof_c, val_c = oof_payer_orig(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 60, trees.RS + 61, trees.RS + 62):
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


def fit_predict_hgb_clean_gamma(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 70, trees.RS + 71):
        model = HistGradientBoostingRegressor(
            loss="gamma", max_iter=900, learning_rate=0.025,
            max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=5.0,
            categorical_features="from_dtype", random_state=seed,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_orig_cat(X_tr, y_tr, X_va):
    """CatBoost Tweedie 1.5 correcting proven payer_duration Poisson prior (ZERO TE)."""
    oof_c, val_c = oof_payer_orig(X_tr, y_tr, X_va)
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 80, trees.RS + 81):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=1800, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=seed, thread_count=6, verbose=0,
        )
        model.fit(tr_c, y_tr / oof_c, cat_features=cat_cols, sample_weight=w)
        preds.append(val_c * model.predict(va_c))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_clean_tw": fit_predict_lgb_clean_tw,
    "lgb_clean_rmse": fit_predict_lgb_clean_rmse,
    "xgb_clean_rmse": fit_predict_xgb_clean_rmse,
    "nightly_v2_xgb": fit_predict_nightly_v2_xgb,
    "payer_orig_lgb_dom": fit_predict_payer_orig_lgb_dom,
    "payer_orig_xgb": fit_predict_payer_orig_xgb,
    "payer_orig_cat": fit_predict_payer_orig_cat,
    "hgb_clean_gamma": fit_predict_hgb_clean_gamma,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
