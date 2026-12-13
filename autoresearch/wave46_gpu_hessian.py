"""Wave 46: GPU XGBoost with Hessian compensation."""

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41
import wave44_tail_gpu_superstars as w44


def fit_predict_xgb_hessian_gpu(X_tr, y_tr, X_va, with_hte=True, tw_p=1.6, alpha=0.30, seed_base=38100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_rate = np.clip(tr["OOF_NIGHTLY_RATE"].to_numpy(float), 10.0, 2000.0)
    w = (s_tr ** 2) * ((oof_rate / 100.0) ** alpha)
    w = w / w.mean()

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=1700, learning_rate=0.015, max_depth=4,
            min_child_weight=5, gamma=0.1, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "xgb_d4_sqrt_forensic_tw16_a03_gpu":     lambda Xtr, ytr, Xva: fit_predict_xgb_hessian_gpu(Xtr, ytr, Xva, True,  1.6, 0.30, 38100),
    "xgb_d4_zte_sqrt_forensic_tw16_a03_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_hessian_gpu(Xtr, ytr, Xva, False, 1.6, 0.30, 38200),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
