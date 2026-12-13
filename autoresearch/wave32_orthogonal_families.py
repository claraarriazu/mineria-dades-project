"""Wave 32: Alternative prior and loss functions for travel spending."""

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
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave19_rare as w19
import wave27_pruned_and_cleaned as w27
import wave28_pruned_and_budget as w28
import wave29_dedupe_and_budget as w29


def luxury_tail_features(df):
    """Explicit high-spend interaction features targeting the Top-12 worst residuals."""
    dom = s7.domain_features(df)
    ingr_mid = dom["INGR_MID"].fillna(dom["INGR_MID"].median()).to_numpy(float)
    paid_n = dom["PAID_LODG_NIGHTS"].to_numpy(float)
    npernoc = df["NPERNOC"].fillna(0.0).to_numpy(float)
    is_abroad = (df["PAISDEST"] != "España").to_numpy(float)
    is_nonmkt = df["ALOJAPRIN"].isin(trees.NON_MARKET).to_numpy(float)
    is_paq = (df["PAQUETE"] == "Sí").to_numpy(float)
    is_biendur = (df["GASTO_BIENDUR"] == "Sí").to_numpy(float)
    trans = df["TRANSPRIN"].fillna("").astype(str)
    is_lux_trans = (trans.str.contains("Crucero") | trans.str.contains("Embarcación")).astype(float).to_numpy()
    is_high_ingr = (df["INGR_HOG"] == "5000 euros o más").astype(float).to_numpy()

    return pd.DataFrame({
        "IS_LUXURY_TRANS": is_lux_trans,
        "LUX_TRANS_X_NIGHTS": is_lux_trans * np.log1p(npernoc),
        "INGR_X_ABROAD": ingr_mid * is_abroad,
        "INGR_X_PAID_NIGHTS": np.log1p(ingr_mid) * np.log1p(paid_n),
        "HIGH_INGR_X_ABROAD": is_high_ingr * is_abroad,
        "BIENDUR_X_NIGHTS": is_biendur * np.log1p(npernoc),
        "BIENDUR_X_INGR": is_biendur * ingr_mid,
        "PAQ_WITH_NONMARKET": is_paq * is_nonmkt,
    }, index=df.index)


def _prep_v3_plus_tail(X_tr, y_tr, X_va, with_hte=True):
    tr, va = w29._prep_v3_rare_budget(X_tr, y_tr, X_va, with_hte=with_hte)
    l_tr, l_va = luxury_tail_features(X_tr), luxury_tail_features(X_va)
    for c in l_tr.columns:
        tr[c] = l_tr[c].to_numpy()
        va[c] = l_va[c].to_numpy()
    return tr, va


def _oof_payer_rare(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w19._pred_payer_rare(w19._fit_payer_rare(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w19._pred_payer_rare(w19._fit_payer_rare(X_tr, y_tr), X_va)
    return oof_c, val_c


def fit_predict_lgb_sqrt_v3(X_tr, y_tr, X_va, seed_base=24100):
    """Variance-stabilizing sqrt(y/s) LGBM with exact OOF variance bias correction mu^2 + sigma^2."""
    tr, va = _prep_v3_plus_tail(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    z_tr = np.sqrt(np.maximum(y_tr / s_tr, 0.0))
    w = s_tr ** 2

    # Inner OOF to estimate unbiased residual variance Var(sqrt(y/s) | X) cleanly
    oof_z = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m_in = LGBMRegressor(
            objective="regression", n_estimators=1200, learning_rate=0.022,
            max_depth=4, num_leaves=12, min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base, n_jobs=2, verbose=-1,
        )
        m_in.fit(tr.iloc[itr], z_tr[itr], sample_weight=w[itr])
        oof_z[iva] = np.maximum(m_in.predict(tr.iloc[iva]), 0.0)
    sigma2 = float(np.average((z_tr - oof_z) ** 2, weights=w))

    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1500, learning_rate=0.018,
            max_depth=4, num_leaves=12, min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + 10 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, z_tr, sample_weight=w)
        mu_va = np.maximum(model.predict(va), 0.0)
        preds.append((mu_va ** 2 + sigma2) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_sqrt_v3_gpu(X_tr, y_tr, X_va, seed_base=24200):
    """Variance-stabilizing sqrt(y/s) GPU XGBoost (ZERO TE) + exact mu^2 + sigma^2."""
    tr, va = _prep_v3_plus_tail(X_tr, y_tr, X_va, with_hte=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    z_tr = np.sqrt(np.maximum(y_tr / s_tr, 0.0))
    w = s_tr ** 2

    oof_z = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m_in = XGBRegressor(
            objective="reg:squarederror", n_estimators=1200, learning_rate=0.018, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5, subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base,
        )
        m_in.fit(tr.iloc[itr], z_tr[itr], sample_weight=w[itr])
        m_in.set_params(device="cpu")
        oof_z[iva] = np.maximum(m_in.predict(tr.iloc[iva]), 0.0)
    sigma2 = float(np.average((z_tr - oof_z) ** 2, weights=w))

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:squarederror", n_estimators=1500, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5, subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * (b + 1),
        )
        model.fit(tr, z_tr, sample_weight=w)
        model.set_params(device="cpu")
        mu_va = np.maximum(model.predict(va), 0.0)
        preds.append((mu_va ** 2 + sigma2) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_dart_v3_tw17(X_tr, y_tr, X_va, seed_base=24300):
    """LightGBM DART (Dropout Additive Regression Trees) with Tweedie p=1.7."""
    tr, va = _prep_v3_plus_tail(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(3):
        model = LGBMRegressor(
            boosting_type="dart", drop_rate=0.08, max_drop=25, skip_drop=0.5,
            objective="tweedie", tweedie_variance_power=1.7,
            n_estimators=1100, learning_rate=0.045, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=4, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_xgb_d4_tw16_gpu(X_tr, y_tr, X_va, seed_base=24400):
    """Poisson-Payer prior + GPU XGBoost Tweedie p=1.6 ratio booster (ZERO TE, ultra-low corr!)."""
    oof_c, val_c = _oof_payer_rare(X_tr, y_tr, X_va)
    tr, va = _prep_v3_plus_tail(X_tr, y_tr, X_va, with_hte=False)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.6,
            n_estimators=1250, learning_rate=0.018, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_cat_d4_tw15(X_tr, y_tr, X_va, seed_base=24500):
    """Poisson-Payer prior + CatBoost d4 Tweedie p=1.5 ratio booster (w = sqrt(oof_c))."""
    oof_c, val_c = _oof_payer_rare(X_tr, y_tr, X_va)
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    l_tr, l_va = luxury_tail_features(X_tr), luxury_tail_features(X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va), (b_tr, b_va), (l_tr, l_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2600, learning_rate=0.025,
            depth=4, l2_leaf_reg=6.0, random_strength=1.2, rsm=0.60,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / oof_c, cat_features=cat_cols, sample_weight=w)
        preds.append(val_c * model.predict(va_c))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_sqrt_v3":           fit_predict_lgb_sqrt_v3,
    "xgb_sqrt_v3_gpu":       fit_predict_xgb_sqrt_v3_gpu,
    "lgb_dart_v3_tw17":      fit_predict_lgb_dart_v3_tw17,
    "payer_xgb_d4_tw16_gpu": fit_predict_payer_xgb_d4_tw16_gpu,
    "payer_cat_d4_tw15":     fit_predict_payer_cat_d4_tw15,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
