"""Wave 47: Hessian compensation for tree models."""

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
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave28_pruned_and_budget as w28
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41


def fit_predict_payer_sqrt_forensic_a025_lgb(X_tr, y_tr, X_va, seed_base=39100):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w41._pred_payer_sqrt_forensic(w41._fit_payer_sqrt_forensic(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w41._pred_payer_sqrt_forensic(w41._fit_payer_sqrt_forensic(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    f_tr = w37.forensic_abroad_feats(X_tr).drop(columns=["NPERNOC_CLIP20"])
    f_va = w37.forensic_abroad_feats(X_va).drop(columns=["NPERNOC_CLIP20"])
    for d1, d2 in [(g_tr, g_va), (r_tr, r_va), (f_tr, f_va)]:
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()

    w = np.sqrt(oof_c) * ((np.clip(oof_c, 50.0, 6000.0) / 500.0) ** 0.25)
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


def fit_predict_lgb_d4_sqrt_forensic_tw125_a02(X_tr, y_tr, X_va, seed_base=39200):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** 0.20)
    w = w / w.mean()

    preds = []
    for i in range(7):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.25,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_hessian_bag(X_tr, y_tr, X_va, tw_p=1.7, alpha=0.35, l2=5.0, n_seeds=4, seed_base=39300):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = w41._add_safe_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr_c["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(n_seeds):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3400, learning_rate=0.025,
            depth=4, l2_leaf_reg=l2, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_sqrt_forensic_a025_lgb":    fit_predict_payer_sqrt_forensic_a025_lgb,
    "lgb_d4_sqrt_forensic_tw125_a02":  fit_predict_lgb_d4_sqrt_forensic_tw125_a02,
    "cat_d4_sqrt_forensic_tw17_a035":  lambda Xtr, ytr, Xva: fit_predict_cat_hessian_bag(Xtr, ytr, Xva, 1.7, 0.35, 5.0, 4, 39300),
    "cat_d4_sqrt_forensic_tw16_a025":  lambda Xtr, ytr, Xva: fit_predict_cat_hessian_bag(Xtr, ytr, Xva, 1.6, 0.25, 4.0, 5, 39400),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
