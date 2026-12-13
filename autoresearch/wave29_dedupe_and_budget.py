"""Wave 29: Clean Data-Cleaning (`dedupe_train_weights`) + Full-Feature `budget_and_paq_features`
+ CatBoost RSM/Langevin & Lossguide Diversity.

Grounded in Wave 27's controlled ablation:
  - Aggressive raw-column pruning + extra TE HURT LGBM (+1.00 EUR) & XGB (+4.13 EUR).
  - Inverse group-size dedupe weighting (`1 / group_size` inside train folds) IMPROVED
    20f CV by -0.26 EUR (160.09 -> 159.83), 15f by -0.25, fresh r100 by -0.28, and long71!

Wave 29 keeps the FULL proven feature sets and adds ONLY:
  1. `budget_and_paq_features` (`N_PAQ_ITEMS` monotonic 470->2056 EUR, `N_EMPRESA_PAID` 2x effect,
     `EST_HOTEL_BUDGET`, `EST_FLIGHT_BUDGET`, `HAS_AGENCY_PAQ`), and
  2. `dedupe_train_weights` (`1 / group_size` strictly inside training folds).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import fixed_nightly
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave26b_lgb as w26b
import wave27_pruned_and_cleaned as w27
import wave28_pruned_and_budget as w28


def _add_budget(tr, va, X_tr, X_va):
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    for c in b_tr.columns:
        tr[c] = b_tr[c].to_numpy()
        va[c] = b_va[c].to_numpy()
    return tr, va


def _prep_v3_rare_budget(X_tr, y_tr, X_va, with_hte=True):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    return _add_budget(tr, va, X_tr, X_va)


def fit_predict_lgb_d4_v3_budget(X_tr, y_tr, X_va, tw_p=1.8, use_dedupe=False, seed_base=21100):
    tr, va = _prep_v3_rare_budget(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_dedupe:
        w = w * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_v3_budget_dedupe_lgb(X_tr, y_tr, X_va, seed_base=21300):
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
    tr, va = _add_budget(tr, va, X_tr, X_va)

    w = np.sqrt(oof_c) * w27.dedupe_train_weights(X_tr)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1150, learning_rate=0.022, num_leaves=15,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_nightly_v3_budget_dedupe_lgb(X_tr, y_tr, X_va, seed_base=21400):
    oof_c, val_c = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    tr, va = _add_budget(tr, va, X_tr, X_va)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1150, learning_rate=0.022,
            num_leaves=15, min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=w)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_xgb_hte_v3_budget_dedupe_tw17(X_tr, y_tr, X_va, seed_base=21500):
    tr, va = _prep_v3_rare_budget(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) * w27.dedupe_train_weights(X_tr)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1650, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_d4_v3_budget_dedupe(X_tr, y_tr, X_va, tw_p=1.7, use_rsm_lang=False, use_lossguide=False, seed_base=21600):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    for c in b_tr.columns:
        tr_c[c] = b_tr[c].to_numpy()
        va_c[c] = b_va[c].to_numpy()
    if use_rsm_lang or use_lossguide:
        cc_tr, cc_va = w28._cross_cats(X_tr), w28._cross_cats(X_va)
        for c in cc_tr.columns:
            tr_c[c] = cc_tr[c].astype(str)
            va_c[c] = cc_va[c].astype(str)
            cat_cols = list(cat_cols) + [c]

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(3):
        if use_lossguide:
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=3000, learning_rate=0.022,
                grow_policy="Lossguide", max_leaves=12, min_data_in_leaf=15,
                l2_leaf_reg=8.0, random_strength=1.2, rsm=0.55,
                subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        elif use_rsm_lang:
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=3800, learning_rate=0.025,
                depth=4, l2_leaf_reg=5.0, random_strength=1.2, rsm=0.55,
                langevin=True, diffusion_temperature=10000.0, border_count=254,
                subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        else:
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=3600, learning_rate=0.025,
                depth=4, l2_leaf_reg=5.0, random_strength=1.2,
                subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_d4_v3_budget_tw18":        lambda Xtr, ytr, Xva: fit_predict_lgb_d4_v3_budget(Xtr, ytr, Xva, 1.8, False, 21100),
    "lgb_d4_v3_budget_dedupe_tw18": lambda Xtr, ytr, Xva: fit_predict_lgb_d4_v3_budget(Xtr, ytr, Xva, 1.8, True,  21200),
    "payer_v3_budget_dedupe_lgb":   fit_predict_payer_v3_budget_dedupe_lgb,
    "nightly_v3_budget_dedupe_lgb": fit_predict_nightly_v3_budget_dedupe_lgb,
    "xgb_hte_v3_budget_dedupe_tw17": fit_predict_xgb_hte_v3_budget_dedupe_tw17,
    "cat_d4_v3_budget_dedupe_tw17": lambda Xtr, ytr, Xva: fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.7, False, False, 21600),
    "cat_d4_rsm_langevin_full":     lambda Xtr, ytr, Xva: fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.7, True,  False, 21700),
    "cat_lossguide_full_tw17":      lambda Xtr, ytr, Xva: fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.7, False, True,  21800),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
