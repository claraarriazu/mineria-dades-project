"""Wave 15: Rollout of External Spain Geo/Economic + High-Spend Activity + Context Features
for XGBoost and payer models.

Following the massive CatBoost breakthrough (`cat_hte_geo_tw15`: -1.00 EUR overall,
-2.47 EUR on fresh r100, -50.5 EUR on long trips), this wave upgrades:
  1. `xgb_geo_tw17`:       Exact `base_xgb` (Tweedie p=1.7, ZERO TE) + 10 geo/survey + luxury-acti
  2. `payer_geo_lgb`:      Upgraded `payer_duration` Poisson prior (+5 dense geo/survey terms)
                           + LightGBM ratio corrector with geo/survey + luxury-acti (ZERO TE)
  3. `hgb_hte_geo_gamma`:  Sklearn HGB Gamma + HTE + 10 geo/survey + luxury-acti
  4. `lgb_pow25_geo_v2`:   #1 single model `lgb_pow25_tw15` + luxury-acti + unsupervised
                           duration/distance context ratios (5-seed bag)
  5. `cat_hte_geo_rmse`:   CatBoost RMSE + HTE + 10 geo/survey + luxury-acti
  6. `cat_hte_geo_tw17`:   CatBoost Tweedie p=1.7 + HTE + 10 geo/survey + luxury-acti
  7. `cat_nightly_geo`:    CatBoost RMSE residual over Fixed+Nightly + 10 geo/survey + luxury-acti
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import fixed_nightly
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave11_multiscale_robust as w11
from feature_ablation import payer_duration_design
from geo import dist_km

_PAYER_DESIGN = payer_duration_design(cost_offset.design)

HIGH_SPEND_ACTI = [
    "ACTI_RELAX", "ACTI_NAVEGA", "ACTI_VISITASCULTU", "ACTI_CIUDADES",
    "ACTI_TEMATICOS", "ACTI_COMPRAS", "ACTI_ESPECDEPOR", "ACTI_GOLF",
    "ACTI_GASTRO", "ACTI_ESPECULTU",
]


def geo_and_activity_features(df):
    """10 Spain geo/economic & survey features + high-spend activity count."""
    out = w11.external_geo_extra_features(df)
    present = [c for c in HIGH_SPEND_ACTI if c in df.columns]
    out["N_HIGH_SPEND_ACTI"] = sum((df[c] == "Sí").to_numpy(float) for c in present)
    if "ACTI_FAMILIA" in df.columns:
        out["IS_FAMILIA_ACTI"] = (df["ACTI_FAMILIA"] == "Sí").astype(float)
    return out


def unsupervised_context_features(X_tr, X_va):
    """Zero-target-leakage duration & distance context ratios fitted on X_tr only."""
    def make_key(df):
        return df["PAISDEST"].fillna("NA").astype(str) + "|" + df["ALOJAPRIN"].fillna("NA").astype(str)

    k_tr, k_va = make_key(X_tr), make_key(X_va)
    n_tr = X_tr["NPERNOC"].to_numpy(float)
    n_va = X_va["NPERNOC"].to_numpy(float)
    g_mean_n = float(n_tr.mean())
    pa_mean_n = pd.Series(n_tr).groupby(k_tr.to_numpy()).mean()

    d_tr = np.nan_to_num(dist_km(X_tr), nan=0.0)
    d_va = np.nan_to_num(dist_km(X_va), nan=0.0)
    tr_key_tr = X_tr["TRANSPRIN"].fillna("NA").astype(str).to_numpy()
    tr_key_va = X_va["TRANSPRIN"].fillna("NA").astype(str).to_numpy()
    tr_mean_d = pd.Series(d_tr).groupby(tr_key_tr).mean()

    freq_prov = X_tr["PROVDEST"].fillna("NA").value_counts()

    def build(df, k, n, d, tk):
        mn = k.map(pa_mean_n).fillna(g_mean_n).to_numpy(float)
        md = pd.Series(tk).map(tr_mean_d).fillna(float(d_tr.mean())).to_numpy(float)
        fp = df["PROVDEST"].fillna("NA").map(freq_prov).fillna(1.0).to_numpy(float)
        return pd.DataFrame({
            "NPERNOC_RATIO_PA": n / (mn + 1.0),
            "NPERNOC_DIFF_PA": n - mn,
            "DIST_RATIO_TRANS": d / (md + 50.0),
            "LOG_FREQ_PROVDEST": np.log1p(fp),
        }, index=df.index)

    return build(X_tr, k_tr, n_tr, d_tr, tr_key_tr), build(X_va, k_va, n_va, d_va, tr_key_va)


# ---------------------------------------------------------------------------
# 1. Upgraded base_xgb (ZERO TE, Tweedie p=1.7 + Spain geo + high-spend acti)
# ---------------------------------------------------------------------------

def fit_predict_xgb_geo_tw17(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = geo_and_activity_features(X_tr), geo_and_activity_features(X_va)
    for c in g_tr.columns:
        tr[c] = g_tr[c].to_numpy()
        va[c] = g_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1600, learning_rate=0.015, max_depth=4,
            min_child_weight=12, reg_lambda=5.0, subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 5100 + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 2. Upgraded Payer Prior (+5 dense geo/survey terms) + LGBM ratio (ZERO TE)
# ---------------------------------------------------------------------------

def _payer_geo_design(df, cats, fixed_enc, slopes_enc):
    base = _PAYER_DESIGN(df, cats, fixed_enc, slopes_enc)
    g = geo_and_activity_features(df)
    dense = csr_matrix(np.column_stack([
        g["DEST_COASTAL"].to_numpy(),
        (g["DEST_TOURISM_TIER"].to_numpy() - 1.5) / 1.5,
        g["SAME_CCAA"].to_numpy(),
        g["GRADO_SATISF_ISNA"].to_numpy(),
        g["IS_MULTI_STAGE"].to_numpy(),
        g["N_HIGH_SPEND_ACTI"].to_numpy() / 3.0,
    ]))
    return hstack([base, dense], format="csr")


def _fit_payer_geo(X_tr, y_tr):
    cats = cost_offset.trip_categories(X_tr)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(X_tr)
    model = PoissonRegressor(alpha=0.003, max_iter=2000, tol=1e-6)
    model.fit(_payer_geo_design(X_tr, cats, fixed_enc, slopes_enc), y_tr / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_geo(prior, df):
    model, fixed_enc, slopes_enc = prior
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(_payer_geo_design(df, cats, fixed_enc, slopes_enc)) * 200.0 * trees.night_scale(df), 10.0)


def fit_predict_payer_geo_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _pred_payer_geo(_fit_payer_geo(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = _pred_payer_geo(_fit_payer_geo(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = geo_and_activity_features(X_tr), geo_and_activity_features(X_va)
    for c in g_tr.columns:
        tr[c] = g_tr[c].to_numpy()
        va[c] = g_va[c].to_numpy()

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(3):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1000, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 5200 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 3. HGB Gamma + HTE + Spain geo + high-spend acti
# ---------------------------------------------------------------------------

def fit_predict_hgb_hte_geo_gamma(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    g_tr, g_va = geo_and_activity_features(X_tr), geo_and_activity_features(X_va)
    for df_tr, df_va in [(hte_tr, hte_va), (g_tr, g_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = HistGradientBoostingRegressor(
            loss="gamma", max_iter=900, learning_rate=0.025,
            max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=5.0,
            categorical_features="from_dtype", random_state=trees.RS + 5300 + i,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 4. #1 Single Model Upgrade: lgb_pow25_geo_v2 (+ luxury acti + context + 5 seeds)
# ---------------------------------------------------------------------------

def fit_predict_lgb_pow25_geo_v2(X_tr, y_tr, X_va):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    ctx_tr, ctx_va = unsupervised_context_features(X_tr, X_va)
    g_tr, g_va = geo_and_activity_features(X_tr), geo_and_activity_features(X_va)
    for c in ("N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI"):
        if c in g_tr.columns:
            tr[c] = g_tr[c].to_numpy()
            va[c] = g_va[c].to_numpy()
    for c in ctx_tr.columns:
        tr[c] = ctx_tr[c].to_numpy()
        va[c] = ctx_va[c].to_numpy()

    s_tr = (X_tr["NPERNOC"].to_numpy(float) + 3.0) ** 0.25
    s_va = (X_va["NPERNOC"].to_numpy(float) + 3.0) ** 0.25
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 5400 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


# ---------------------------------------------------------------------------
# 5–7. CatBoost Geo Upgrades (RMSE, Tweedie 1.7, Nightly Residual)
# ---------------------------------------------------------------------------

def _cat_geo_frames(X_tr, y_tr, X_va, with_hte=True):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = geo_and_activity_features(X_tr), geo_and_activity_features(X_va)
    adds = [(g_tr, g_va)]
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return w7._cat_clean_prep(tr, va)


def fit_predict_cat_hte_geo_rmse(X_tr, y_tr, X_va):
    tr_c, va_c, cat_cols = _cat_geo_frames(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + 5500 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_hte_geo_tw17(X_tr, y_tr, X_va):
    tr_c, va_c, cat_cols = _cat_geo_frames(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.7", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + 5600 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_nightly_geo(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt")
    val_c = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")

    tr_c, va_c, cat_cols = _cat_geo_frames(X_tr, y_tr, X_va, with_hte=False)
    tr_c["EXPECTED_COST"] = oof_c
    va_c["EXPECTED_COST"] = val_c
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=2000, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=trees.RS + 5700 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, (y_tr - oof_c) / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va_c) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


REGISTRY = {
    "xgb_geo_tw17": fit_predict_xgb_geo_tw17,
    "payer_geo_lgb": fit_predict_payer_geo_lgb,
    "hgb_hte_geo_gamma": fit_predict_hgb_hte_geo_gamma,
    "lgb_pow25_geo_v2": fit_predict_lgb_pow25_geo_v2,
    "cat_hte_geo_rmse": fit_predict_cat_hte_geo_rmse,
    "cat_hte_geo_tw17": fit_predict_cat_hte_geo_tw17,
    "cat_nightly_geo": fit_predict_cat_nightly_geo,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
