"""Wave 42: Tail-Unbiased CPU Models (Pure RMSE + Low-Power Tweedie p=1.15/1.30 +
Hessian-Compensated Weighting + Raw-Euro CatBoost) on Safe `sqrt(NPERNOC + 5)` + `forensic_abroad_feats`.

Why Wave 42:
  - Root cause: Tweedie p=1.6 downweights 3,500+ EUR trips by ~76x relative to 250 EUR trips.
  - Wave 42 fixes tail compression AT THE MODEL LEVEL using pure RMSE (p=0), low-power Tweedie
    (p=1.15, 1.30), Hessian-compensated weighting (`alpha=0.3`), and raw-euro (`s=1.0`) CatBoost!
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave22_cat_d5_revolution as w22
import wave41_safe_sqrt_forensic as w41


def fit_predict_lgb_tail_unbiased(X_tr, y_tr, X_va, tw_p=1.15, alpha=0.0, seed_base=34100):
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
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_tail_unbiased(X_tr, y_tr, X_va, loss="Tweedie:variance_power=1.3", depth=4, iters=3400, alpha=0.0, raw_eur=False, seed_base=34300):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = w41._add_safe_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    if raw_eur:
        s_tr, s_va = np.ones(len(X_tr), dtype=float), np.ones(len(X_va), dtype=float)
    else:
        s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    oof_rate = np.clip(tr_c["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=loss, iterations=iters, learning_rate=0.025,
            depth=depth, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_d4_sqrt_forensic_tw115":     lambda Xtr, ytr, Xva: fit_predict_lgb_tail_unbiased(Xtr, ytr, Xva, 1.15, 0.0, 34100),
    "lgb_d4_sqrt_forensic_tw16_a03":  lambda Xtr, ytr, Xva: fit_predict_lgb_tail_unbiased(Xtr, ytr, Xva, 1.60, 0.3, 34200),
    "cat_d4_sqrt_forensic_tw13":      lambda Xtr, ytr, Xva: fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.3",  4, 3400, 0.0, False, 34300),
    "cat_d4_sqrt_forensic_tw16_a03":  lambda Xtr, ytr, Xva: fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.6",  4, 3400, 0.3, False, 34400),
    "cat_d4_sqrt_forensic_rmse":      lambda Xtr, ytr, Xva: fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "RMSE",                        4, 3200, 0.0, False, 34500),
    "cat_d3_sqrt_forensic_rmse":      lambda Xtr, ytr, Xva: fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "RMSE",                        3, 4200, 0.0, False, 34600),
    "cat_d4_raweur_forensic_tw14":    lambda Xtr, ytr, Xva: fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.4",  4, 3400, 0.0, True,  34700),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
