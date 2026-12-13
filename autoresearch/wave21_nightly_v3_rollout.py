"""Wave 21: Rolling out the `nightly_v3_rare` Ridge Prior Breakthrough (161.53 ZERO TE!).

Wave 20's `nightly_v3_rare_lgb` jumped -0.96 EUR over `nightly_v2_geo_lgb` (and -2.08 EUR
over `base_selective_nightly`) to 161.53 +/- 15.26 (long71=595.17) with ZERO TE.

This wave rolls out `nightly_v3_rare` to 3 more boosters + adds HTE to our 23.6%-weight
`payer_geo_rare` prior (all 20 grouped dev folds):
  1. `nightly_v3_rare_hte_lgb`: `nightly_v3_rare` Ridge prior + HTE + geo_v2 + rare flags LGBM
  2. `nightly_v3_rare_xgb`:     `nightly_v3_rare` Ridge prior + XGBoost RMSE residual (ZERO TE)
  3. `nightly_v3_rare_hgb`:     `nightly_v3_rare` Ridge prior + Sklearn HGB residual (ZERO TE)
  4. `payer_geo_rare_hte_lgb`:  Wave 19's 165.62 `payer_geo_rare` Poisson prior + HTE LGBM
"""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave19_rare as w19
import wave20_payer_superstar as w20


def _oof_nightly_v3(X_tr, y_tr, X_va):
    oof = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt", w20._nightly_v3_features)
    val = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt", w20._nightly_v3_features)
    return oof, val


def fit_predict_nightly_v3_rare_hte_lgb(X_tr, y_tr, X_va):
    oof_c, val_c = _oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1150, learning_rate=0.022,
            num_leaves=15, min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 12100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_nightly_v3_rare_xgb(X_tr, y_tr, X_va):
    oof_c, val_c = _oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=False)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = XGBRegressor(
            objective="reg:squarederror", enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1050, learning_rate=0.022, max_depth=4,
            min_child_weight=10, subsample=0.75, colsample_bytree=0.55,
            reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 12200 + i, n_jobs=2,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_nightly_v3_rare_hgb(X_tr, y_tr, X_va):
    oof_c, val_c = _oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=False)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=900, learning_rate=0.025,
            max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=8.0,
            categorical_features="from_dtype", random_state=trees.RS + 12300 + i,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_payer_geo_rare_hte_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w19._pred_payer_rare(w19._fit_payer_rare(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w19._pred_payer_rare(w19._fit_payer_rare(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va), (hte_tr, hte_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1100, learning_rate=0.022, num_leaves=15,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 12400 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "nightly_v3_rare_hte_lgb": fit_predict_nightly_v3_rare_hte_lgb,
    "nightly_v3_rare_xgb": fit_predict_nightly_v3_rare_xgb,
    "nightly_v3_rare_hgb": fit_predict_nightly_v3_rare_hgb,
    "payer_geo_rare_hte_lgb": fit_predict_payer_geo_rare_hte_lgb,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
