"""Wave 45: Mining the Tweedie Hessian-Compensation (`w = s^2 * (oof_rate/100)^alpha`) Goldmine!

Wave 42's `cat_d4_sqrt_forensic_tw16_a03` shattered every single-model record in history:
  20f = 154.52 +/- 16.19 | 15f = 154.77 | r100 = 153.79 | long71 = 564.08 (-11.1 EUR vs alpha=0!)

Wave 45 rolls this mathematical breakthrough across all core CatBoost slots on safe `sqrt` scale:
  1. `cat_d3_sqrt_forensic_tw16_a03`:   depth=3, tw=1.6, alpha=0.30 (targeting ~154.5 & long71 ~540!)
  2. `cat_d4_sqrt_forensic_tw16_a045`:  depth=4, tw=1.6, alpha=0.45 (stronger tail compensation)
  3. `cat_d4_sqrt_forensic_tw15_a03`:   depth=4, tw=1.5, alpha=0.30 (lower Tweedie p + alpha=0.30)
  4. `cat_d4_tailfeat_sqrt_tw16_a03`:   Upgrades the NO-OOF_NIGHTLY `tailfeat` slot!
  5. `cat_d3_tailfeat_sqrt_tw16_a03`:   Clean depth=3 NO-OOF_NIGHTLY `tailfeat` + alpha=0.30!
  6. `cat_d4_zte_sqrt_forensic_tw16_a03`: Zero-TE depth=4 CatBoost + alpha=0.30!
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave26_d4_goldmine as w26
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41
import wave42_tail_unbiased_models as w42


def fit_predict_cat_tailfeat_hessian(X_tr, y_tr, X_va, depth=4, iters=3400, tw_p=1.6, alpha=0.30, seed_base=37400):
    """NO-OOF_NIGHTLY CatBoost (preserves low correlation!) using oof_nightly_v3 ONLY for Hessian sample_weight."""
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    f_tr = w37.forensic_abroad_feats(X_tr).drop(columns=["NPERNOC_CLIP20"])
    f_va = w37.forensic_abroad_feats(X_va).drop(columns=["NPERNOC_CLIP20"])
    for d1, d2 in [(l_tr, l_va), (f_tr, f_va)]:
        for c in d1.columns:
            tr_c[c], va_c[c] = d1[c].to_numpy(), d2[c].to_numpy()

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_n, _ = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    oof_rate = np.clip(oof_n / s_tr, 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=iters, learning_rate=0.025,
            depth=depth, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_zte_hessian(X_tr, y_tr, X_va, tw_p=1.6, alpha=0.30, seed_base=37600):
    tr_c, va_c, cat_cols = w26._prep_cat_full_v3(X_tr, y_tr, X_va, with_hte=False)
    tr_c, va_c = w41._add_safe_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr_c["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3400, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "cat_d3_sqrt_forensic_tw16_a03":    lambda Xtr, ytr, Xva: w42.fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.6", 3, 4500, 0.30, False, 37100),
    "cat_d4_sqrt_forensic_tw16_a045":   lambda Xtr, ytr, Xva: w42.fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.6", 4, 3400, 0.45, False, 37200),
    "cat_d4_sqrt_forensic_tw15_a03":    lambda Xtr, ytr, Xva: w42.fit_predict_cat_tail_unbiased(Xtr, ytr, Xva, "Tweedie:variance_power=1.5", 4, 3400, 0.30, False, 37300),
    "cat_d4_tailfeat_sqrt_tw16_a03":    lambda Xtr, ytr, Xva: fit_predict_cat_tailfeat_hessian(Xtr, ytr, Xva, 4, 3400, 1.6, 0.30, 37400),
    "cat_d3_tailfeat_sqrt_tw16_a03":    lambda Xtr, ytr, Xva: fit_predict_cat_tailfeat_hessian(Xtr, ytr, Xva, 3, 4500, 1.6, 0.30, 37500),
    "cat_d4_zte_sqrt_forensic_tw16_a03": lambda Xtr, ytr, Xva: fit_predict_cat_zte_hessian(Xtr, ytr, Xva, 1.6, 0.30, 37600),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
