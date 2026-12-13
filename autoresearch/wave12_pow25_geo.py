"""Wave 12: Optimal Duration Power (`power=0.25–0.35`) + External Spain Geo/Economic Features
across ALL 4 Tree Families (LightGBM, CatBoost, XGBoost, HistGradientBoosting).

Wave 11 discovered that `y / (NPERNOC + 3)^0.25` + external Spain geo/economic features
(`ORIGIN_GDP_PC`, `DEST_COASTAL`, `DEST_TOURISM_TIER`, `SAME_CCAA`, `SEA_CROSSING`,
`TRAVEL_PARTY_FRAC`, `GRADO_SATISF_ISNA`, `IS_MULTI_STAGE`) set a new all-time #1
single-model record (`lgb_pow25_tw15`: 20f=159.39, 15f=159.06, long71=608.26).

This wave brings that exact breakthrough to:
  1. `lgb_pow35_tw16`:      LightGBM Tweedie p=1.6, power=0.35 + HTE + geo + ordinals
  2. `xgb_hte_pow25_tw17`:  XGBoost Tweedie p=1.7, power=0.25 + HTE + geo + ordinals
  3. `hgb_hte_pow25_gamma`: Sklearn HGB Gamma, power=0.25 + HTE + geo + ordinals
  4. `cat_hte_pow25_tw15`:  CatBoost Tweedie p=1.5, power=0.25 + HTE + geo + ordinals
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave7_clean_nonte as w7
import wave11_multiscale_robust as w11


def _pow_scale(df, offset=3.0, power=0.25):
    return (df["NPERNOC"].to_numpy(float) + offset) ** power


def fit_predict_lgb_pow35_tw16(X_tr, y_tr, X_va):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = _pow_scale(X_tr, 4.0, 0.35), _pow_scale(X_va, 4.0, 0.35)
    preds = []
    for i in range(3):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.6,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 2100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_hte_pow25_tw17(X_tr, y_tr, X_va):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = _pow_scale(X_tr, 3.0, 0.25), _pow_scale(X_va, 3.0, 0.25)
    preds = []
    for i in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1500, learning_rate=0.018, max_depth=4,
            min_child_weight=15, subsample=0.7, colsample_bytree=0.55,
            reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 2200 + i, n_jobs=2,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_hgb_hte_pow25_gamma(X_tr, y_tr, X_va):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = _pow_scale(X_tr, 3.0, 0.25), _pow_scale(X_va, 3.0, 0.25)
    preds = []
    for i in range(2):
        model = HistGradientBoostingRegressor(
            loss="gamma", max_iter=900, learning_rate=0.025,
            max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=5.0,
            categorical_features="from_dtype", random_state=trees.RS + 2300 + i,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_hte_pow25_tw15(X_tr, y_tr, X_va):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = _pow_scale(X_tr, 3.0, 0.25), _pow_scale(X_va, 3.0, 0.25)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + 2400 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_pow35_tw16": fit_predict_lgb_pow35_tw16,
    "xgb_hte_pow25_tw17": fit_predict_xgb_hte_pow25_tw17,
    "hgb_hte_pow25_gamma": fit_predict_hgb_hte_pow25_gamma,
    "cat_hte_pow25_tw15": fit_predict_cat_hte_pow25_tw15,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
