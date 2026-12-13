"""Wave 40: Random Forest, ExtraTrees and shallow GPU XGBoost."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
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


def _prep_rf_numeric(X_tr, y_tr, X_va):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w37._add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va)
    for c in tr.columns:
        if not pd.api.types.is_numeric_dtype(tr[c]):
            tr[c] = tr[c].cat.codes if hasattr(tr[c], "cat") else pd.factorize(tr[c])[0]
            va[c] = va[c].cat.codes if hasattr(va[c], "cat") else pd.factorize(va[c])[0]
        else:
            v1 = tr[c].to_numpy(float)
            v2 = va[c].to_numpy(float)
            med = float(np.nanmedian(v1)) if np.isfinite(v1).any() else 0.0
            tr[c] = np.where(np.isfinite(v1), v1, med)
            va[c] = np.where(np.isfinite(v2), v2, med)
    return tr, va


def fit_predict_rf_logscale_forensic(X_tr, y_tr, X_va):
    tr, va = _prep_rf_numeric(X_tr, y_tr, X_va)
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)
    model = RandomForestRegressor(
        n_estimators=600, max_features=0.33, min_samples_leaf=4,
        random_state=trees.RS + 32100, n_jobs=4,
    )
    model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
    return np.maximum(model.predict(va) * s_va, 0.0)


def fit_predict_et_logscale_forensic(X_tr, y_tr, X_va):
    tr, va = _prep_rf_numeric(X_tr, y_tr, X_va)
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)
    model = ExtraTreesRegressor(
        n_estimators=600, max_features=0.45, min_samples_leaf=4,
        random_state=trees.RS + 32200, n_jobs=4,
    )
    model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
    return np.maximum(model.predict(va) * s_va, 0.0)


def fit_predict_xgb_logscale_d_gpu(X_tr, y_tr, X_va, max_depth=4, tw_p=1.5, n_est=1700, seed_base=32300):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w37._add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=n_est, learning_rate=0.015, max_depth=max_depth,
            min_child_weight=5, gamma=0.1, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "rf_logscale_forensic":             fit_predict_rf_logscale_forensic,
    "et_logscale_forensic":             fit_predict_et_logscale_forensic,
    "xgb_d4_logscale_forensic_tw15_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_logscale_d_gpu(Xtr, ytr, Xva, 4, 1.5, 1700, 32300),
    "xgb_d3_logscale_forensic_tw15_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_logscale_d_gpu(Xtr, ytr, Xva, 3, 1.5, 2200, 32400),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
