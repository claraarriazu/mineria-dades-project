"""Wave 26: Mining the CatBoost `depth=4` + `v3` Context + Tweedie Goldmine!

Wave 25's `cat_hte_geo_d4_v3_tw17` shattered every single-model record at
157.02 +/- 15.23 (15f=156.70, r100=158.00, long71=605.10)!

Wave 26 systematically explores the neighborhood of this breakthrough (all 20 folds):
  1. `cat_d4_v3_tw18`:       depth=4, Tweedie p=1.8 (closer to Gamma!), 3400 iters, v3 + rare + HTE
  2. `cat_d4_v3_tw19`:       depth=4, Tweedie p=1.9, 3400 iters, v3 + rare + HTE
  3. `cat_d4_v3_tw16`:       depth=4, Tweedie p=1.6, 3400 iters, v3 + rare + HTE
  4. `cat_d4_v3_tw15`:       depth=4, Tweedie p=1.5 + v3 + rare + HTE
  5. `cat_d3_v3_tw17`:       depth=3, 4500 iters, Tweedie p=1.7 + v3 + rare + HTE
  6. `cat_d4_v3_full_tw17`:  depth=4, Tweedie p=1.7 + v3 + rare + compact domain + full ordinals + HTE!
  7. `cat_d4_v3_zero_te_17`: ZERO-TE depth=4, Tweedie p=1.7 + v3 + rare + domain + ordinals!
  8. `cat_d4_v3_irls_tw17`:  depth=4, Tweedie p=1.7 + v3 + rare + HTE + 2-pass IRLS Cauchy downweight!
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave22_cat_d5_revolution as w22


def _prep_cat_full_v3(X_tr, y_tr, X_va, with_hte=True):
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    o_tr, o_va = survey_ordinals.ordinal_features(X_tr), survey_ordinals.ordinal_features(X_va)
    adds = [(g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va), (o_tr, o_va)]
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return w7._cat_clean_prep(tr, va)


def fit_predict_cat_d4_full(X_tr, y_tr, X_va, tw_p=1.7, with_hte=True, seed_base=17600):
    tr_c, va_c, cat_cols = _prep_cat_full_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3600, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_d4_irls(X_tr, y_tr, X_va, tw_p=1.7, seed_base=17800):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    oof_p1 = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m1 = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=1800, learning_rate=0.04,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base, thread_count=8, verbose=0,
        )
        m1.fit(tr_c.iloc[itr], y_tr[itr] / s_tr[itr], cat_features=cat_cols, sample_weight=s_tr[itr] ** 2)
        oof_p1[iva] = m1.predict(tr_c.iloc[iva]) * s_tr[iva]

    w_rob = 1.0 / (1.0 + (np.abs(y_tr - oof_p1) / 1300.0) ** 2)
    w_final = (s_tr ** 2) * w_rob

    preds = []
    for i in range(2):
        m2 = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3400, learning_rate=0.028,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + 10 + i, thread_count=8, verbose=0,
        )
        m2.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w_final)
        preds.append(m2.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "cat_d4_v3_tw18":       lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3400, "Tweedie:variance_power=1.8", True, True, 17100),
    "cat_d4_v3_tw19":       lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3400, "Tweedie:variance_power=1.9", True, True, 17200),
    "cat_d4_v3_tw16":       lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3400, "Tweedie:variance_power=1.6", True, True, 17300),
    "cat_d4_v3_tw15":       lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3400, "Tweedie:variance_power=1.5", True, True, 17400),
    "cat_d3_v3_tw17":       lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 3, 4500, "Tweedie:variance_power=1.7", True, True, 17500),
    "cat_d4_v3_full_tw17":  lambda Xtr, ytr, Xva: fit_predict_cat_d4_full(Xtr, ytr, Xva, 1.7, True,  17600),
    "cat_d4_v3_zero_te_17": lambda Xtr, ytr, Xva: fit_predict_cat_d4_full(Xtr, ytr, Xva, 1.7, False, 17700),
    "cat_d4_v3_irls_tw17":  lambda Xtr, ytr, Xva: fit_predict_cat_d4_irls(Xtr, ytr, Xva, 1.7, 17800),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
