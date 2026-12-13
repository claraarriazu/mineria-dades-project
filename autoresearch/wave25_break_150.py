"""Wave 25: Pushing Past €151.00 Across All 20 Folds (CatBoost d=4/3 + Rare-Enriched Multi-Scale LGBM).

Wave 22 proved CatBoost `depth=4` (158.45 +/- 15.28, 15f=158.21 #1 overall) and
`depth=5` (158.34 +/- 17.24, r100=158.50 #1 overall) are the exact sweet spot.

Wave 25 adds:
  1. `lgb_pow25_rare_v2`:     #1 LGBM `lgb_pow25_geo_v2` + rare flags (min_child=15, reg_lambda=8, 5 seeds)
  2. `lgb_pow35_rare_tw16`:   #1 LGBM `lgb_pow35_tw16_v2` + rare flags (min_child=15, reg_lambda=8, 5 seeds)
  3. `cat_hte_geo_d4_v3_tw17`: CatBoost depth=4, 3200 iters, Tweedie p=1.7 + v3 + rare + HTE
  4. `cat_hte_geo_d4_rmse`:    CatBoost depth=4, 3200 iters, RMSE + geo + rare + HTE
  5. `cat_hte_geo_d3_tw15`:    CatBoost depth=3, 4000 iters, Tweedie p=1.5 + geo + rare + HTE
"""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave16_context_v2 as w16
import wave19_rare as w19
import wave22_cat_d5_revolution as w22


def _fit_lgb_rare(X_tr, y_tr, X_va, offset, power, tw_p, seed_base):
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
            n_estimators=1350, learning_rate=0.022, num_leaves=15,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_pow25_rare_v2":      lambda Xtr, ytr, Xva: _fit_lgb_rare(Xtr, ytr, Xva, 3.0, 0.25, 1.5, 16100),
    "lgb_pow35_rare_tw16":    lambda Xtr, ytr, Xva: _fit_lgb_rare(Xtr, ytr, Xva, 4.0, 0.35, 1.6, 16200),
    "cat_hte_geo_d4_v3_tw17": lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3200, "Tweedie:variance_power=1.7", True, True, 16300),
    "cat_hte_geo_d4_rmse":    lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 4, 3200, "RMSE", False, True, 16400),
    "cat_hte_geo_d3_tw15":    lambda Xtr, ytr, Xva: w22._fit_cat_d(Xtr, ytr, Xva, 3, 4000, "Tweedie:variance_power=1.5", False, True, 16500),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
