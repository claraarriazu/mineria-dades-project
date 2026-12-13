"""Wave 16: Rolling out the `geo_v2` Breakthrough (Spain Geo + High-Spend Activity +
Unsupervised Context Ratios) across Multi-Scale LGBM, IRLS, Nightly v2, and GPU XGBoost.

Wave 15's `lgb_pow25_geo_v2` shattered the 159 EUR barrier (15f=158.84, 20f=159.24,
long71=606.29) using zero-leakage unsupervised duration/distance context ratios
(`NPERNOC_RATIO_PA`, `NPERNOC_DIFF_PA`, `DIST_RATIO_TRANS`, `LOG_FREQ_PROVDEST`)
plus `N_HIGH_SPEND_ACTI` / `IS_FAMILIA_ACTI` and our 10 external Spain geo features.

This wave adds 7 fast, high-diversity `geo_v2` models (all 20 grouped dev folds):
  1. `lgb_irls_geo_v2`:      2-pass IRLS Cauchy robust LGBM + geo_v2 (5 seeds)
  2. `lgb_pow25_tw17_v2`:    power=0.25, Tweedie p=1.7 + geo_v2 (5 seeds)
  3. `lgb_pow35_tw16_v2`:    power=0.35, Tweedie p=1.6 + geo_v2 (5 seeds)
  4. `lgb_pow25_gamma_v2`:   power=0.25, Gamma p=2.0 + geo_v2 (5 seeds)
  5. `lgb_pow25_zero_te_v2`: ZERO-TE power=0.25 Tweedie 1.5 + geo_v2 (5 seeds)
  6. `nightly_v2_geo_lgb`:   Nightly v2 Ridge residual + geo_v2 (ZERO TE, 5 seeds)
  7. `xgb_geo_v2_tw17`:      GPU XGBoost Tweedie p=1.7 + geo_v2 (ZERO TE, 3 seeds)
"""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave7_clean_nonte as w7
import wave11_multiscale_robust as w11
import wave15_geo_rollout as w15


def prep_geo_v2(X_tr, y_tr, X_va, with_hte=True):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=with_hte)
    ctx_tr, ctx_va = w15.unsupervised_context_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    for c in ("N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI"):
        if c in g_tr.columns:
            tr[c] = g_tr[c].to_numpy()
            va[c] = g_va[c].to_numpy()
    for c in ctx_tr.columns:
        tr[c] = ctx_tr[c].to_numpy()
        va[c] = ctx_va[c].to_numpy()
    return tr, va


def fit_predict_lgb_irls_geo_v2(X_tr, y_tr, X_va):
    tr, va = prep_geo_v2(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_p1 = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m1 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=800, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, random_state=trees.RS + 6100,
            n_jobs=2, verbose=-1,
        )
        m1.fit(tr.iloc[itr], y_tr[itr] / s_tr[itr], sample_weight=s_tr[itr] ** 2)
        oof_p1[iva] = m1.predict(tr.iloc[iva]) * s_tr[iva]

    w_rob = 1.0 / (1.0 + (np.abs(y_tr - oof_p1) / 1200.0) ** 2)
    w_final = (s_tr ** 2) * w_rob
    preds = []
    for i in range(5):
        m2 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 6110 + i, n_jobs=2, verbose=-1,
        )
        m2.fit(tr, y_tr / s_tr, sample_weight=w_final)
        preds.append(m2.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _fit_lgb_v2(X_tr, y_tr, X_va, offset, power, obj, tw_p, with_hte, seed_base):
    tr, va = prep_geo_v2(X_tr, y_tr, X_va, with_hte=with_hte)
    s_tr = (X_tr["NPERNOC"].to_numpy(float) + offset) ** power
    s_va = (X_va["NPERNOC"].to_numpy(float) + offset) ** power
    kw = dict(objective=obj)
    if obj == "tweedie":
        kw["tweedie_variance_power"] = tw_p
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            **kw,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_nightly_v2_geo_lgb(X_tr, y_tr, X_va):
    oof_c, val_c = w7._oof_nightly_v2(X_tr, y_tr, X_va)
    tr, va = prep_geo_v2(X_tr, y_tr, X_va, with_hte=False)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1050, learning_rate=0.022,
            num_leaves=15, min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 6600 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_xgb_geo_v2_tw17(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w15.unsupervised_context_features(X_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (ctx_tr, ctx_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1600, learning_rate=0.015, max_depth=4,
            min_child_weight=12, reg_lambda=5.0, subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 6700 + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_irls_geo_v2": fit_predict_lgb_irls_geo_v2,
    "lgb_pow25_tw17_v2": lambda Xtr, ytr, Xva: _fit_lgb_v2(Xtr, ytr, Xva, 3.0, 0.25, "tweedie", 1.7, True, 6200),
    "lgb_pow35_tw16_v2": lambda Xtr, ytr, Xva: _fit_lgb_v2(Xtr, ytr, Xva, 4.0, 0.35, "tweedie", 1.6, True, 6300),
    "lgb_pow25_gamma_v2": lambda Xtr, ytr, Xva: _fit_lgb_v2(Xtr, ytr, Xva, 3.0, 0.25, "gamma", None, True, 6400),
    "lgb_pow25_zero_te_v2": lambda Xtr, ytr, Xva: _fit_lgb_v2(Xtr, ytr, Xva, 3.0, 0.25, "tweedie", 1.5, False, 6500),
    "nightly_v2_geo_lgb": fit_predict_nightly_v2_geo_lgb,
    "xgb_geo_v2_tw17": fit_predict_xgb_geo_v2_tw17,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
