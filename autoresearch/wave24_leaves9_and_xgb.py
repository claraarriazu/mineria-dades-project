"""Wave 24: Shallower LightGBM (`num_leaves=9`) + Upgraded `max_depth=4/5` GPU XGBoost.

Inspired by CatBoost `depth=5` (158.34) and `depth=4` (158.45, 15f=158.21 #1 overall):
  1. `lgb_pow25_l9_v2`:       num_leaves=9, lr=0.015, 2200 trees, power=0.25 + geo_v2 + rare flags
  2. `lgb_pow35_l9_tw16_v2`:  num_leaves=9, lr=0.015, 2200 trees, power=0.35, Tweedie 1.6 + geo_v2 + rare
  3. `xgb_hte_v3_lowmc_tw17`: GPU XGBoost max_depth=4 + HTE + v3 + rare + min_child_weight=5, reg_lambda=12
  4. `xgb_geo_v3_d5_tw17`:    ZERO-TE GPU XGBoost max_depth=5, min_child_weight=15, reg_lambda=15 + v3 + rare
"""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave5_hte
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave17_v3_breakthrough as w17
import wave19_rare as w19


def _fit_lgb_l9(X_tr, y_tr, X_va, offset, power, tw_p, seed_base):
    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    s_tr = (X_tr["NPERNOC"].to_numpy(float) + offset) ** power
    s_va = (X_va["NPERNOC"].to_numpy(float) + offset) ** power
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=2200, learning_rate=0.015, num_leaves=9,
            min_child_samples=12, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.8,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _fit_xgb_gpu(X_tr, y_tr, X_va, depth, mcw, reg_l, with_hte, seed_base):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    adds = [(g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va)]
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
            n_estimators=1650, learning_rate=0.015, max_depth=depth,
            min_child_weight=mcw, reg_lambda=reg_l, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.5,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_pow25_l9_v2":       lambda Xtr, ytr, Xva: _fit_lgb_l9(Xtr, ytr, Xva, 3.0, 0.25, 1.5, 15100),
    "lgb_pow35_l9_tw16_v2":  lambda Xtr, ytr, Xva: _fit_lgb_l9(Xtr, ytr, Xva, 4.0, 0.35, 1.6, 15200),
    "xgb_hte_v3_lowmc_tw17": lambda Xtr, ytr, Xva: _fit_xgb_gpu(Xtr, ytr, Xva, 4, 5, 12.0, True,  15300),
    "xgb_geo_v3_d5_tw17":    lambda Xtr, ytr, Xva: _fit_xgb_gpu(Xtr, ytr, Xva, 5, 15, 15.0, False, 15400),
    "xgb_hte_v3_d5_tw17":    lambda Xtr, ytr, Xva: _fit_xgb_gpu(Xtr, ytr, Xva, 5, 15, 15.0, True,  15500),
    "xgb_geo_v3_d6_tw17":    lambda Xtr, ytr, Xva: _fit_xgb_gpu(Xtr, ytr, Xva, 6, 20, 20.0, False, 15600),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
