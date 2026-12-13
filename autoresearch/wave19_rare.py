"""Wave 19: Rare High-Value Slice Fixes (Crucero, 5-star, GASTO_BIENDUR) + Huber Loss + Low-min_child.

Residual analysis found systematic under-prediction on
rare high-spend slices that trees with `min_child_samples=20` cannot isolate:
  - TRANSPRIN == Crucero (n=11):     +179.5 EUR bias
  - NESTR_PPAL == 5 estrellas (n=38): +70.7 EUR bias
  - GASTO_BIENDUR == Sí (n=37):       +60.5 EUR bias
  - PAISDEST == América (n=46):       +41.0 EUR bias

Models (all 20 grouped dev folds, lockbox untouched):
  1. `payer_geo_rare_lgb`:    Upgraded `payer_geo` Poisson prior (+ IS_CRUISE, IS_5STAR, IS_BIENDUR)
                              + LGBM (`min_child_samples=10, reg_lambda=10`, 5 seeds, ZERO TE)
  2. `lgb_pow35_lowmc_v2`:    #1 `lgb_pow35_tw16_v2` with `min_child_samples=8, reg_lambda=12` + rare flags
  3. `lgb_pow25_lowmc_v2`:    #2 `lgb_pow25_geo_v2` with `min_child_samples=8, reg_lambda=12` + rare flags
  4. `lgb_pow35_huber_v2`:    `power=0.35`, `objective="huber"` (`alpha=900`) + `geo_v2` (5 seeds)
  5. `xgb_geo_v3_lowmc_tw17`: GPU XGBoost `p=1.7` + `v3` context + `min_child_weight=5, reg_lambda=12` (ZERO TE)
  6. `cat_hte_geo_v3_tw17`:   CatBoost Tweedie `p=1.7` + HTE + `v3` context + rare flags
  7. `cat_hte_geo_d5_tw15`:   CatBoost `depth=5` (lower variance) + HTE + `geo_v2` + rare flags
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave17_v3_breakthrough as w17


def rare_high_spend_flags(df):
    return pd.DataFrame({
        "RARE_CRUISE": ((df["TRANSPRIN"] == "Crucero") | (df["ALOJAPRIN"] == "Crucero")).astype(float),
        "RARE_5STAR": (df["NESTR_PPAL"] == "5 estrellas").astype(float),
        "RARE_BIENDUR": (df["GASTO_BIENDUR"] == "Sí").astype(float),
        "RARE_AMERICA": (df["PAISDEST"] == "América").astype(float),
        "RARE_AGENCY_TR": df["RESERV_TRANSP"].fillna("").str.startswith("En una agencia de viajes").astype(float),
    }, index=df.index)


def _payer_rare_design(df, cats, fixed_enc, slopes_enc):
    base = w15._payer_geo_design(df, cats, fixed_enc, slopes_enc)
    rf = rare_high_spend_flags(df)
    dur = np.log((df["NPERNOC"].to_numpy(float) + 1.0) / 6.0)
    extra = csr_matrix(np.column_stack([
        rf["RARE_CRUISE"].to_numpy(),
        rf["RARE_5STAR"].to_numpy(),
        rf["RARE_5STAR"].to_numpy() * dur,
        rf["RARE_BIENDUR"].to_numpy(),
        rf["RARE_AGENCY_TR"].to_numpy(),
    ]))
    return hstack([base, extra], format="csr")


def _fit_payer_rare(X_tr, y_tr):
    cats = cost_offset.trip_categories(X_tr)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(X_tr)
    model = PoissonRegressor(alpha=0.003, max_iter=2000, tol=1e-6)
    model.fit(_payer_rare_design(X_tr, cats, fixed_enc, slopes_enc), y_tr / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_rare(prior, df):
    model, fixed_enc, slopes_enc = prior
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(_payer_rare_design(df, cats, fixed_enc, slopes_enc)) * 200.0 * trees.night_scale(df), 10.0)


def fit_predict_payer_geo_rare_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _pred_payer_rare(_fit_payer_rare(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = _pred_payer_rare(_fit_payer_rare(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = rare_high_spend_flags(X_tr), rare_high_spend_flags(X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va)]:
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
            random_state=trees.RS + 9100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _fit_lgb_lowmc(X_tr, y_tr, X_va, offset, power, obj, tw_p, seed_base):
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = rare_high_spend_flags(X_tr), rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    s_tr = (X_tr["NPERNOC"].to_numpy(float) + offset) ** power
    s_va = (X_va["NPERNOC"].to_numpy(float) + offset) ** power
    kw = dict(objective=obj)
    if obj == "tweedie":
        kw["tweedie_variance_power"] = tw_p
    elif obj == "huber":
        kw["alpha"] = 350.0  # on rate scale y / (N+4)^0.35 (~900 EUR for typical trip)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            **kw,
            n_estimators=1350, learning_rate=0.02, num_leaves=15,
            min_child_samples=8, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=12.0, reg_alpha=0.8,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_geo_v3_lowmc_tw17(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = rare_high_spend_flags(X_tr), rare_high_spend_flags(X_va)
    for df_tr, df_va in [(g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1650, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.55,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 9500 + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_v3_tw17(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = rare_high_spend_flags(X_tr), rare_high_spend_flags(X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va), (hte_tr, hte_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.7", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + 9600 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_d5_tw15(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = rare_high_spend_flags(X_tr), rare_high_spend_flags(X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va), (hte_tr, hte_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2600, learning_rate=0.03,
            depth=5, l2_leaf_reg=5.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + 9700 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_geo_rare_lgb": fit_predict_payer_geo_rare_lgb,
    "lgb_pow35_lowmc_v2": lambda Xtr, ytr, Xva: _fit_lgb_lowmc(Xtr, ytr, Xva, 4.0, 0.35, "tweedie", 1.6, 9200),
    "lgb_pow25_lowmc_v2": lambda Xtr, ytr, Xva: _fit_lgb_lowmc(Xtr, ytr, Xva, 3.0, 0.25, "tweedie", 1.5, 9300),
    "lgb_pow35_huber_v2": lambda Xtr, ytr, Xva: _fit_lgb_lowmc(Xtr, ytr, Xva, 4.0, 0.35, "huber", None, 9400),
    "xgb_geo_v3_lowmc_tw17": fit_predict_xgb_geo_v3_lowmc_tw17,
    "cat_hte_geo_v3_tw17": fit_predict_cat_v3_tw17,
    "cat_hte_geo_d5_tw15": fit_predict_cat_d5_tw15,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
