"""Wave 31: GPU XGBoost with Tweedie power 1.6."""

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import fixed_nightly
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave27_pruned_and_cleaned as w27
import wave28_pruned_and_budget as w28
import wave29_dedupe_and_budget as w29


def fit_predict_xgb_zero_te_tw16(X_tr, y_tr, X_va, max_depth=4, use_dedupe=False, seed_base=23100):
    tr, va = w29._prep_v3_rare_budget(X_tr, y_tr, X_va, with_hte=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_dedupe:
        w = w * w27.dedupe_train_weights(X_tr)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.6,
            n_estimators=1650, learning_rate=0.015, max_depth=max_depth,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "xgb_geo_v3_lowmc_tw16_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_zero_te_tw16(Xtr, ytr, Xva, 4, False, 23100),
    "xgb_geo_v3_d5_tw16_gpu":    lambda Xtr, ytr, Xva: fit_predict_xgb_zero_te_tw16(Xtr, ytr, Xva, 5, True,  23200),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
