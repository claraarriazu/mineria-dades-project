"""Wave 33: Variance-Stabilizing `sqrt(y/s)` CatBoost + Payer-Additive CatBoost +
Tail-Feature Upgrades for #1 CatBoost (`cat_d4_v3_tw16`) and #1 Diversifier (`payer_geo_rare_lgb`).

Models (all evaluated on identical 20 grouped dev folds):
  1. `payer_tail_lgb`:          ZERO-TE `payer_geo_rare_lgb` + `luxury_tail_features` + `budget_and_paq_features`
  2. `cat_sqrt_d4_v3`:          CatBoost d4 RMSE on `sqrt(y/s)` + exact OOF `mu^2 + sigma^2` bias correction!
  3. `cat_d4_v3_tailfeat_tw16`: Direct ablation of `luxury_tail_features` on all-time #1 `cat_d4_v3_tw16` (156.82)
  4. `payer_additive_cat_d4`:   Poisson-Payer prior + CatBoost d4 ADDITIVE residual `(y - oof_c) / s` (no ratio blow-up!)
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare
import struct_7comp as s7
import trees
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave19_rare as w19
import wave22_cat_d5_revolution as w22
import wave28_pruned_and_budget as w28
import wave32_orthogonal_families as w32


def fit_predict_payer_tail_lgb(X_tr, y_tr, X_va, seed_base=25100):
    """ZERO-TE Poisson-Payer prior + LGBM ratio with luxury_tail + budget features (clean sqrt(oof_c) weights)."""
    oof_c, val_c = w32._oof_payer_rare(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va), (b_tr, b_va), (l_tr, l_va)]:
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
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_sqrt_d4_v3(X_tr, y_tr, X_va, seed_base=25200):
    """CatBoost d4 RMSE on variance-stabilizing sqrt(y/s) + exact OOF mu^2 + sigma^2."""
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    for df_tr, df_va in [(b_tr, b_va), (l_tr, l_va)]:
        for c in df_tr.columns:
            tr_c[c] = df_tr[c].to_numpy()
            va_c[c] = df_va[c].to_numpy()

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    z_tr = np.sqrt(np.maximum(y_tr / s_tr, 0.0))
    w = s_tr ** 2

    oof_z = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m_in = CatBoostRegressor(
            loss_function="RMSE", iterations=2200, learning_rate=0.03,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base, thread_count=8, verbose=0,
        )
        m_in.fit(tr_c.iloc[itr], z_tr[itr], cat_features=cat_cols, sample_weight=w[itr])
        oof_z[iva] = np.maximum(m_in.predict(tr_c.iloc[iva]), 0.0)
    sigma2 = float(np.average((z_tr - oof_z) ** 2, weights=w))

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=3400, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + 10 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, z_tr, cat_features=cat_cols, sample_weight=w)
        mu_va = np.maximum(model.predict(va_c), 0.0)
        preds.append((mu_va ** 2 + sigma2) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_d4_v3_tailfeat_tw16(X_tr, y_tr, X_va, seed_base=25300):
    """Direct ablation of luxury_tail_features on all-time #1 cat_d4_v3_tw16 (156.82)."""
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    for c in l_tr.columns:
        tr_c[c] = l_tr[c].to_numpy()
        va_c[c] = l_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.6", iterations=3400, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_additive_cat_d4(X_tr, y_tr, X_va, seed_base=25400):
    """Poisson-Payer prior + CatBoost d4 ADDITIVE RMSE residual `(y - oof_c) / s` (zero ratio blow-up!)."""
    oof_c, val_c = w32._oof_payer_rare(X_tr, y_tr, X_va)
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va), (b_tr, b_va), (l_tr, l_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=2400, learning_rate=0.025,
            depth=4, l2_leaf_reg=8.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, (y_tr - oof_c) / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_tail_lgb":          fit_predict_payer_tail_lgb,
    "cat_sqrt_d4_v3":          fit_predict_cat_sqrt_d4_v3,
    "cat_d4_v3_tailfeat_tw16": fit_predict_cat_d4_v3_tailfeat_tw16,
    "payer_additive_cat_d4":   fit_predict_payer_additive_cat_d4,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
