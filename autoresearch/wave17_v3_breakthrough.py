"""Wave 17: Peer group context and Poisson payer priors."""

import sys
import time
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
import wave11_multiscale_robust as w11
import wave15_geo_rollout as w15
import wave16_context_v2 as w16


def expanded_context_v3(X_tr, X_va):
    """Zero-target-leakage peer-group context features fitted strictly on X_tr."""
    c2_tr, c2_va = w15.unsupervised_context_features(X_tr, X_va)

    n_tr, n_va = X_tr["NPERNOC"].to_numpy(float), X_va["NPERNOC"].to_numpy(float)
    g_n = float(n_tr.mean())
    prov_mean_n = pd.Series(n_tr).groupby(X_tr["PROVDEST"].fillna("NA").to_numpy()).mean()

    pt_tr = X_tr["PAISDEST"].fillna("NA").astype(str) + "|" + X_tr["TRANSPRIN"].fillna("NA").astype(str)
    pt_va = X_va["PAISDEST"].fillna("NA").astype(str) + "|" + X_va["TRANSPRIN"].fillna("NA").astype(str)
    pt_mean_n = pd.Series(n_tr).groupby(pt_tr.to_numpy()).mean()

    ed_tr, ed_va = X_tr["EDAD"].to_numpy(float), X_va["EDAD"].to_numpy(float)
    g_ed = float(np.nanmean(ed_tr))
    mot_mean_ed = pd.Series(ed_tr).groupby(X_tr["MOTIV"].fillna("NA").to_numpy()).mean()

    ng_tr = sum((X_tr[c] == "Sí").to_numpy(float) for c in s7.GASTO_COLS)
    ng_va = sum((X_va[c] == "Sí").to_numpy(float) for c in s7.GASTO_COLS)
    aloj_mean_ng = pd.Series(ng_tr).groupby(X_tr["ALOJAPRIN"].fillna("NA").to_numpy()).mean()

    freq_trip = trees.trip_regime(X_tr).astype(str).value_counts()

    def pack(df, base_c, n, pt, ed, ng):
        pn = df["PROVDEST"].fillna("NA").map(prov_mean_n).fillna(g_n).to_numpy(float)
        ptn = pt.map(pt_mean_n).fillna(g_n).to_numpy(float)
        med = df["MOTIV"].fillna("NA").map(mot_mean_ed).fillna(g_ed).to_numpy(float)
        mng = df["ALOJAPRIN"].fillna("NA").map(aloj_mean_ng).fillna(float(ng_tr.mean())).to_numpy(float)
        ft = trees.trip_regime(df).astype(str).map(freq_trip).fillna(1.0).to_numpy(float)
        extra = pd.DataFrame({
            "NPERNOC_RATIO_PROV": n / (pn + 1.0),
            "NPERNOC_RATIO_PT": n / (ptn + 1.0),
            "EDAD_DIFF_MOTIV": ed - med,
            "N_GASTO_DIFF_ALOJA": ng - mng,
            "LOG_FREQ_TRIP_REG": np.log1p(ft),
        }, index=df.index)
        return pd.concat([base_c, extra], axis=1)

    return pack(X_tr, c2_tr, n_tr, pt_tr, ed_tr, ng_tr), pack(X_va, c2_va, n_va, pt_va, ed_va, ng_va)


def prep_geo_v3(X_tr, y_tr, X_va, with_hte=True):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=with_hte)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = expanded_context_v3(X_tr, X_va)
    for c in ("N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI"):
        if c in g_tr.columns:
            tr[c] = g_tr[c].to_numpy()
            va[c] = g_va[c].to_numpy()
    for c in ctx_tr.columns:
        tr[c] = ctx_tr[c].to_numpy()
        va[c] = ctx_va[c].to_numpy()
    return tr, va


def fit_predict_payer_geo_v2_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w15._pred_payer_geo(w15._fit_payer_geo(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w15._pred_payer_geo(w15._fit_payer_geo(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = expanded_context_v3(X_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (ctx_tr, ctx_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1050, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 7100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _fit_lgb_v3(X_tr, y_tr, X_va, offset, power, tw_p, seed_base):
    tr, va = prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    s_tr = (X_tr["NPERNOC"].to_numpy(float) + offset) ** power
    s_va = (X_va["NPERNOC"].to_numpy(float) + offset) ** power
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1350, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_v3_tw17(X_tr, y_tr, X_va, with_hte=False, seed_base=7400):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = expanded_context_v3(X_tr, X_va)
    adds = [(g_tr, g_va), (ctx_tr, ctx_va)]
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1600, learning_rate=0.015, max_depth=4,
            min_child_weight=12, reg_lambda=5.0, subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_geo_v3(X_tr, y_tr, X_va, depth=6, tw_p=1.5, seed_base=7700):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = expanded_context_v3(X_tr, X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    for df_tr, df_va in [(g_tr, g_va), (ctx_tr, ctx_va), (hte_tr, hte_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=2200, learning_rate=0.03,
            depth=depth, l2_leaf_reg=6.0 if depth <= 6 else 10.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_geo_v2_lgb": fit_predict_payer_geo_v2_lgb,
    "lgb_pow35_v3": lambda Xtr, ytr, Xva: _fit_lgb_v3(Xtr, ytr, Xva, 4.0, 0.35, 1.6, 7200),
    "lgb_pow25_v3": lambda Xtr, ytr, Xva: _fit_lgb_v3(Xtr, ytr, Xva, 3.0, 0.25, 1.5, 7300),
    "xgb_geo_v3_tw17": lambda Xtr, ytr, Xva: fit_predict_xgb_v3_tw17(Xtr, ytr, Xva, False, 7400),
    "xgb_hte_v3_tw17": lambda Xtr, ytr, Xva: fit_predict_xgb_v3_tw17(Xtr, ytr, Xva, True, 7500),
    "cat_hte_geo_v3_tw15": lambda Xtr, ytr, Xva: fit_predict_cat_geo_v3(Xtr, ytr, Xva, 6, 1.5, 7700),
    "cat_hte_geo_v3_d7": lambda Xtr, ytr, Xva: fit_predict_cat_geo_v3(Xtr, ytr, Xva, 7, 1.5, 7800),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
