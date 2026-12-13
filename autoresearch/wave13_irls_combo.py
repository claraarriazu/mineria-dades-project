"""Wave 13: IRLS with sublinear duration scaling and geographic features."""

import sys
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import fixed_nightly
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave7_clean_nonte as w7
import wave11_multiscale_robust as w11


def fit_predict_lgb_pow25_irls(X_tr, y_tr, X_va, tw_p=1.5, n_seeds=3, seed_base=3100):
    tr, va = w11._prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    s_tr = (X_tr["NPERNOC"].to_numpy(float) + 3.0) ** 0.25
    s_va = (X_va["NPERNOC"].to_numpy(float) + 3.0) ** 0.25

    oof_p1 = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m1 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=800, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, random_state=trees.RS + seed_base,
            n_jobs=2, verbose=-1,
        )
        m1.fit(tr.iloc[itr], y_tr[itr] / s_tr[itr], sample_weight=s_tr[itr] ** 2)
        oof_p1[iva] = m1.predict(tr.iloc[iva]) * s_tr[iva]

    w_rob = 1.0 / (1.0 + (np.abs(y_tr - oof_p1) / 1200.0) ** 2)
    w_final = (s_tr ** 2) * w_rob

    preds = []
    for i in range(n_seeds):
        m2 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + 10 + i, n_jobs=2, verbose=-1,
        )
        m2.fit(tr, y_tr / s_tr, sample_weight=w_final)
        preds.append(m2.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_pow25_irls_tw15": lambda Xtr, ytr, Xva: fit_predict_lgb_pow25_irls(Xtr, ytr, Xva, tw_p=1.5, n_seeds=3, seed_base=3100),
    "lgb_pow25_irls_tw16": lambda Xtr, ytr, Xva: fit_predict_lgb_pow25_irls(Xtr, ytr, Xva, tw_p=1.6, n_seeds=5, seed_base=3200),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
