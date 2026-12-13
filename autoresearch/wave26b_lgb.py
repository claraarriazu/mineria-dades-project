"""Wave 26: Shallow LightGBM with Tweedie loss and a payer prior."""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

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


def _fit_lgb_d4(X_tr, y_tr, X_va, tw_p=1.7, seed_base=18100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_payer_rare_tw17_lgb(X_tr, y_tr, X_va):
    """Wave 19's 165.62 `payer_geo_rare` Poisson prior with Tweedie p=1.7 LGBM ratio (ZERO TE)."""
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w19._pred_payer_rare(w19._fit_payer_rare(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w19._pred_payer_rare(w19._fit_payer_rare(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for df_tr, df_va in [(g_tr, g_va), (r_tr, r_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()

    w = np.power(oof_c, 0.3)  # Tweedie p=1.7 euro-variance weight ~ cost^(2-1.7)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.7,
            n_estimators=1200, learning_rate=0.02, num_leaves=12,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 18300 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_d4_v3_tw17":       lambda Xtr, ytr, Xva: _fit_lgb_d4(Xtr, ytr, Xva, 1.7, 18100),
    "lgb_d4_v3_tw18":       lambda Xtr, ytr, Xva: _fit_lgb_d4(Xtr, ytr, Xva, 1.8, 18200),
    "payer_rare_tw17_lgb":  fit_predict_payer_rare_tw17_lgb,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
