"""Wave 35: The `OOF_NIGHTLY_V3` Linear-Prior Feature + `IS_LUXURY_TRANS` Breakthrough!

Fast 5-fold r0 ablation (`task-911` & `task-915`) discovered a massive -1.19 EUR single-model
jump (160.01 -> 158.82) by feeding leak-free inner-OOF `OOF_NIGHTLY_RATE` (`oof_nightly_v3 / s`),
`OOF_NIGHTLY_LOG` (`log1p(oof_nightly_v3)`), and `IS_LUXURY_TRANS` (Crucero/Embarcación)
directly as features into shallow `depth=4` Tweedie boosters!

Why it works:
  - Shallow `depth=4` trees (16 leaves) cannot linearly sum 100+ sparse one-hot categorical
    coefficients; `OOF_NIGHTLY_V3` supplies that exact regularized linear-additive backbone,
    letting Tweedie `d4` trees focus all 16 leaves on multiplicative interactions & tails!
  - `IS_LUXURY_TRANS` directly fixes our #2 and #3 worst residuals (yacht/cruise with
    non-market lodging).

Models (all evaluated on identical 20 grouped dev folds):
  1. `lgb_d4_v3_nightly_lux_tw18`:        5-seed LGBM d4 Tweedie 1.8 + OOF nightly_v3 + IS_LUXURY_TRANS
  2. `lgb_d4_v3_nightly_lux_tw17`:        5-seed LGBM d4 Tweedie 1.7 + OOF nightly_v3 + IS_LUXURY_TRANS
  3. `xgb_d4_v3_nightly_lux_tw16_gpu`:    5-seed GPU XGB d4 Tweedie 1.6 + HTE + OOF nightly_v3 + IS_LUXURY_TRANS
  4. `xgb_d4_zte_nightly_lux_tw16_gpu`:   5-seed GPU XGB d4 Tweedie 1.6 ZERO-TE + OOF nightly_v3 + IS_LUXURY_TRANS
  5. `cat_d4_v3_nightly_lux_tw16`:        3-seed CatBoost d4 Tweedie 1.6 + OOF nightly_v3 + IS_LUXURY_TRANS
  6. `cat_d3_v3_nightly_lux_tw17`:        3-seed CatBoost d3 Tweedie 1.7 + OOF nightly_v3 + IS_LUXURY_TRANS
  7. `cat_d4_zte_nightly_lux_tw16`:       3-seed CatBoost d4 Tweedie 1.6 ZERO-TE + OOF nightly_v3 + IS_LUXURY_TRANS
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave26_d4_goldmine as w26
import wave32_orthogonal_families as w32


def _add_nightly_and_lux(tr, va, X_tr, y_tr, X_va, s_tr, s_va):
    oof_n, val_n = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr["OOF_NIGHTLY_RATE"] = oof_n / s_tr
    va["OOF_NIGHTLY_RATE"] = val_n / s_va
    tr["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(oof_n, 0.0))
    va["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(val_n, 0.0))
    tr["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_tr)["IS_LUXURY_TRANS"].to_numpy()
    va["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_va)["IS_LUXURY_TRANS"].to_numpy()
    return tr, va


def fit_predict_lgb_nightly_lux(X_tr, y_tr, X_va, tw_p=1.8, seed_base=27100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    tr, va = _add_nightly_and_lux(tr, va, X_tr, y_tr, X_va, s_tr, s_va)

    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_nightly_lux_gpu(X_tr, y_tr, X_va, tw_p=1.6, with_hte=True, seed_base=27300):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    tr, va = _add_nightly_and_lux(tr, va, X_tr, y_tr, X_va, s_tr, s_va)

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=1650, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_nightly_lux(X_tr, y_tr, X_va, tw_p=1.6, depth=4, iters=3400, with_hte=True, seed_base=27500):
    if with_hte:
        tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    else:
        tr_c, va_c, cat_cols = w26._prep_cat_full_v3(X_tr, y_tr, X_va, with_hte=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    tr_c, va_c = _add_nightly_and_lux(tr_c, va_c, X_tr, y_tr, X_va, s_tr, s_va)

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=iters, learning_rate=0.025,
            depth=depth, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_nightly_ratio_lgb(X_tr, y_tr, X_va, tw_p=1.5, seed_base=27800):
    """ZERO-TE Poisson-Payer ratio LGBM + `NIGHTLY_TO_PAYER` ratio feature (-10.9 EUR r0 breakthrough!)."""
    oof_c, val_c = w32._oof_payer_rare(X_tr, y_tr, X_va)
    oof_n, val_n = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for d1, d2 in [(g_tr, g_va), (r_tr, r_va)]:
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    tr["NIGHTLY_TO_PAYER"] = oof_n / np.maximum(oof_c, 1.0)
    va["NIGHTLY_TO_PAYER"] = val_n / np.maximum(val_c, 1.0)

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1150, learning_rate=0.022, num_leaves=15,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_d4_v3_nightly_lux_tw18":      lambda Xtr, ytr, Xva: fit_predict_lgb_nightly_lux(Xtr, ytr, Xva, 1.8, 27100),
    "lgb_d4_v3_nightly_lux_tw17":      lambda Xtr, ytr, Xva: fit_predict_lgb_nightly_lux(Xtr, ytr, Xva, 1.7, 27200),
    "xgb_d4_v3_nightly_lux_tw16_gpu":  lambda Xtr, ytr, Xva: fit_predict_xgb_nightly_lux_gpu(Xtr, ytr, Xva, 1.6, True,  27300),
    "xgb_d4_zte_nightly_lux_tw16_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_nightly_lux_gpu(Xtr, ytr, Xva, 1.6, False, 27400),
    "cat_d4_v3_nightly_lux_tw16":      lambda Xtr, ytr, Xva: fit_predict_cat_nightly_lux(Xtr, ytr, Xva, 1.6, 4, 3400, True,  27500),
    "cat_d3_v3_nightly_lux_tw17":      lambda Xtr, ytr, Xva: fit_predict_cat_nightly_lux(Xtr, ytr, Xva, 1.7, 3, 4500, True,  27600),
    "cat_d4_zte_nightly_lux_tw16":     lambda Xtr, ytr, Xva: fit_predict_cat_nightly_lux(Xtr, ytr, Xva, 1.6, 4, 3400, False, 27700),
    "payer_nightly_ratio_lgb":         lambda Xtr, ytr, Xva: fit_predict_payer_nightly_ratio_lgb(Xtr, ytr, Xva, 1.5, 27800),
    "payer_nightly_ratio_tw16_lgb":    lambda Xtr, ytr, Xva: fit_predict_payer_nightly_ratio_lgb(Xtr, ytr, Xva, 1.6, 27900),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
