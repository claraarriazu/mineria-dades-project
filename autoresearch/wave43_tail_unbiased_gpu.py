"""Wave 43: Low-power Tweedie and RMSE XGBoost with forensic features."""

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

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
import wave28_pruned_and_budget as w28
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41


def fit_predict_xgb_tail_unbiased_gpu(X_tr, y_tr, X_va, obj="reg:tweedie", tw_p=1.25, seed_base=35100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    preds = []
    for b in range(5):
        kw = dict(
            objective=obj, n_estimators=1700, learning_rate=0.015, max_depth=4,
            min_child_weight=5, gamma=0.1, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        if obj == "reg:tweedie":
            kw["tweedie_variance_power"] = tw_p
        model = XGBRegressor(**kw)
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "xgb_d4_sqrt_forensic_tw125_gpu":  lambda Xtr, ytr, Xva: fit_predict_xgb_tail_unbiased_gpu(Xtr, ytr, Xva, "reg:tweedie", 1.25, 35100),
    "xgb_d4_sqrt_forensic_rmse_gpu":   lambda Xtr, ytr, Xva: fit_predict_xgb_tail_unbiased_gpu(Xtr, ytr, Xva, "reg:squarederror", 1.0, 35200),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
