"""Wave 30: CatBoost Tweedie p=1.60/1.65 Superstars + Depth-3 tw16 + RSM/Langevin + Lossguide + Zero-TE.

Wave 26 discovered that `p=1.6` is the exact Tweedie optimum for `depth=4` CatBoost:
  - `cat_d4_v3_tw16`: 156.82 +/- 14.70 (15f=156.82, r100=156.81, long71=595.98) — ALL-TIME #1!
  - `cat_d3_v3_tw17`: 157.76 +/- 13.47 (long71=588.61) — lowest std and best CatBoost on long trips!

Wave 30 combines `p=1.60/1.65` with our new `budget_and_paq_features`, `dedupe_train_weights`,
`depth=3`, `rsm=0.55 + langevin=True + border_count=254`, `grow_policy='Lossguide'`, and a
ZERO-TE `d4_v3_tw16` superstar!
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave22_cat_d5_revolution as w22
import wave26_d4_goldmine as w26
import wave27_pruned_and_cleaned as w27
import wave28_pruned_and_budget as w28
import wave29_dedupe_and_budget as w29


def fit_cat_d3_tw16(X_tr, y_tr, X_va, use_budget_dedupe=True, seed_base=22100):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_budget_dedupe:
        b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
        for c in b_tr.columns:
            tr_c[c] = b_tr[c].to_numpy()
            va_c[c] = b_va[c].to_numpy()
        w = w * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.6", iterations=4500, learning_rate=0.025,
            depth=3, l2_leaf_reg=5.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_cat_d4_zero_te_tw16(X_tr, y_tr, X_va, seed_base=22500):
    tr_c, va_c, cat_cols = w26._prep_cat_full_v3(X_tr, y_tr, X_va, with_hte=False)
    b_tr, b_va = w28.budget_and_paq_features(X_tr), w28.budget_and_paq_features(X_va)
    for c in b_tr.columns:
        tr_c[c] = b_tr[c].to_numpy()
        va_c[c] = b_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) * w27.dedupe_train_weights(X_tr)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.6", iterations=3600, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, rsm=0.65,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "cat_d3_v3_tw16_bd":       lambda Xtr, ytr, Xva: fit_cat_d3_tw16(Xtr, ytr, Xva, True, 22100),
    "cat_d4_v3_tw16_bd":       lambda Xtr, ytr, Xva: w29.fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.60, False, False, 22200),
    "cat_d4_v3_tw165_bd":      lambda Xtr, ytr, Xva: w29.fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.65, False, False, 22300),
    "cat_d4_rsm_lang_tw16":    lambda Xtr, ytr, Xva: w29.fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.60, True,  False, 22400),
    "cat_lossguide_tw16":      lambda Xtr, ytr, Xva: w29.fit_predict_cat_d4_v3_budget_dedupe(Xtr, ytr, Xva, 1.60, False, True,  22600),
    "cat_d4_v3_zero_te_tw16":  fit_cat_d4_zero_te_tw16,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
