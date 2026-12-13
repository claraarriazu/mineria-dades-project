"""Wave 22: The CatBoost `depth=5` (and `depth=4`) Revolution!

Wave 19 discovered that reducing CatBoost oblivious tree depth from 6 (64 leaves)
to 5 (32 leaves, 2600 iters) + Spain geo + rare high-spend flags shattered every
CatBoost record (`cat_hte_geo_d5_tw15`: r0=158.65, long71=626.7 — beating depth=6
by -2.00 EUR and even beating our #1 LightGBM on r0 by -0.96 EUR!).

Wave 22 rolls out `depth=5` (and tests `depth=4`) across all key CatBoost roles:
  1. `cat_hte_geo_d5_v3_tw17`: depth=5, Tweedie p=1.7 + v3 context + rare flags + HTE
  2. `cat_hte_geo_d5_v3_tw15`: depth=5, Tweedie p=1.5 + v3 context + rare flags + HTE
  3. `cat_hte_geo_d4_tw15`:    depth=4 (16 leaves, 3200 iters), Tweedie p=1.5 + geo + rare + HTE
  4. `cat_hte_geo_d5_rmse`:    depth=5, RMSE loss + geo + rare flags + HTE
  5. `cat_clean_d5_tw15`:      ZERO-TE depth=5, Tweedie p=1.5 + geo + rare flags
  6. `cat_nightly_v3_d5`:      ZERO-TE depth=5 CatBoost RMSE residual over `nightly_v3_rare` Ridge prior
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixed_nightly
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21


def _prep_cat_frames(X_tr, y_tr, X_va, with_v3=False, with_hte=True):
    tr, va = trees.fold_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    adds = [(g_tr, g_va), (r_tr, r_va)]
    if with_v3:
        adds.append(w17.expanded_context_v3(X_tr, X_va))
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return w7._cat_clean_prep(tr, va)


def _fit_cat_d(X_tr, y_tr, X_va, depth, iters, loss, with_v3, with_hte, seed_base):
    tr_c, va_c, cat_cols = _prep_cat_frames(X_tr, y_tr, X_va, with_v3=with_v3, with_hte=with_hte)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function=loss, iterations=iters, learning_rate=0.03,
            depth=depth, l2_leaf_reg=5.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_nightly_v3_d5(X_tr, y_tr, X_va):
    oof_c, val_c = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr_c, va_c, cat_cols = _prep_cat_frames(X_tr, y_tr, X_va, with_v3=False, with_hte=False)
    tr_c["EXPECTED_COST"] = oof_c
    va_c["EXPECTED_COST"] = val_c
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(2):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=2400, learning_rate=0.03,
            depth=5, l2_leaf_reg=6.0, random_strength=1.5,
            subsample=0.8, random_seed=trees.RS + 13600 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, (y_tr - oof_c) / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va_c) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


REGISTRY = {
    "cat_hte_geo_d5_v3_tw17": lambda Xtr, ytr, Xva: _fit_cat_d(Xtr, ytr, Xva, 5, 2600, "Tweedie:variance_power=1.7", True, True, 13100),
    "cat_hte_geo_d5_v3_tw15": lambda Xtr, ytr, Xva: _fit_cat_d(Xtr, ytr, Xva, 5, 2600, "Tweedie:variance_power=1.5", True, True, 13200),
    "cat_hte_geo_d4_tw15":    lambda Xtr, ytr, Xva: _fit_cat_d(Xtr, ytr, Xva, 4, 3200, "Tweedie:variance_power=1.5", False, True, 13300),
    "cat_hte_geo_d5_rmse":    lambda Xtr, ytr, Xva: _fit_cat_d(Xtr, ytr, Xva, 5, 2600, "RMSE", False, True, 13400),
    "cat_clean_d5_tw15":      lambda Xtr, ytr, Xva: _fit_cat_d(Xtr, ytr, Xva, 5, 2600, "Tweedie:variance_power=1.5", False, False, 13500),
    "cat_nightly_v3_d5":      fit_predict_cat_nightly_v3_d5,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
