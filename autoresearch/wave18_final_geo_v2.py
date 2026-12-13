"""Wave 18: Geographic context for CatBoost and payer priors."""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15


def fit_predict_payer_geo_ctx_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w15._pred_payer_geo(w15._fit_payer_geo(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w15._pred_payer_geo(w15._fit_payer_geo(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w15.unsupervised_context_features(X_tr, X_va)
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
            random_state=trees.RS + 8100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_hte_geo_v2(X_tr, y_tr, X_va, depth=6, tw_p=1.5, seed_base=8200):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w15.unsupervised_context_features(X_tr, X_va)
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
    "payer_geo_ctx_lgb": fit_predict_payer_geo_ctx_lgb,
    "cat_hte_geo_v2_tw15": lambda Xtr, ytr, Xva: fit_predict_cat_hte_geo_v2(Xtr, ytr, Xva, 6, 1.5, 8200),
    "cat_hte_geo_v2_d7": lambda Xtr, ytr, Xva: fit_predict_cat_hte_geo_v2(Xtr, ytr, Xva, 7, 1.5, 8300),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
