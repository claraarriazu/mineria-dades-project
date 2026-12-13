"""Wave 48: Low-variance tree models with feature and node subsampling."""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41
import wave44_tail_gpu_superstars as w44


def fit_predict_lgb_extratrees(X_tr, y_tr, X_va, tw_p=1.4, alpha=0.20, seed_base=40100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(7):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p, extra_trees=True,
            n_estimators=2200, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_topology(X_tr, y_tr, X_va, policy="Depthwise", tw_p=1.6, alpha=0.30, seed_base=40300):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = w41._add_safe_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr_c["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(3):
        if policy == "Depthwise":
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=2800, learning_rate=0.022,
                grow_policy="Depthwise", depth=4, min_data_in_leaf=15,
                l2_leaf_reg=8.0, random_strength=1.2, rsm=0.60, subsample=0.8,
                random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        elif policy == "Lossguide":
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=2800, learning_rate=0.022,
                grow_policy="Lossguide", max_leaves=12, min_data_in_leaf=15,
                l2_leaf_reg=8.0, random_strength=1.2, rsm=0.60, subsample=0.8,
                random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        else:  # SymmetricTree with RSM=0.60 + border_count=254
            model = CatBoostRegressor(
                loss_function=f"Tweedie:variance_power={tw_p}", iterations=3600, learning_rate=0.024,
                depth=4, l2_leaf_reg=6.0, random_strength=1.5, rsm=0.60, border_count=254,
                subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
            )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_lowvar_gpu(X_tr, y_tr, X_va, max_depth=4, tw_p=1.5, alpha=0.20, col_node=0.40, mcw=6, seed_base=40600):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=1800, learning_rate=0.015, max_depth=max_depth,
            min_child_weight=mcw, gamma=0.1, reg_lambda=14.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.50, colsample_bynode=col_node,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_extratrees_sqrt_forensic_tw14": lambda Xtr, ytr, Xva: fit_predict_lgb_extratrees(Xtr, ytr, Xva, 1.4, 0.20, 40100),
    "lgb_extratrees_sqrt_forensic_tw16": lambda Xtr, ytr, Xva: fit_predict_lgb_extratrees(Xtr, ytr, Xva, 1.6, 0.30, 40200),
    "cat_depthwise_sqrt_forensic_a03":   lambda Xtr, ytr, Xva: fit_predict_cat_topology(Xtr, ytr, Xva, "Depthwise", 1.6, 0.30, 40300),
    "cat_lossguide_sqrt_forensic_a03":   lambda Xtr, ytr, Xva: fit_predict_cat_topology(Xtr, ytr, Xva, "Lossguide", 1.6, 0.30, 40400),
    "cat_d4_rsm_sqrt_forensic_a03":      lambda Xtr, ytr, Xva: fit_predict_cat_topology(Xtr, ytr, Xva, "SymmetricTree", 1.6, 0.30, 40500),
    "xgb_d4_nodecol_sqrt_tw15_gpu":      lambda Xtr, ytr, Xva: fit_predict_xgb_lowvar_gpu(Xtr, ytr, Xva, 4, 1.5, 0.20, 0.40, 6, 40600),
    "xgb_d5_sqrt_forensic_tw14_gpu":     lambda Xtr, ytr, Xva: fit_predict_xgb_lowvar_gpu(Xtr, ytr, Xva, 5, 1.4, 0.00, 0.50, 10, 40700),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
