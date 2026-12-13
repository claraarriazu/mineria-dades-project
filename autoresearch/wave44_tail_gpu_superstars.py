"""Wave 44: GPU tree models with additional tail features."""

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import prepare
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave41_safe_sqrt_forensic as w41


def _oof_payer_sqrt_forensic(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w41._pred_payer_sqrt_forensic(w41._fit_payer_sqrt_forensic(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w41._pred_payer_sqrt_forensic(w41._fit_payer_sqrt_forensic(X_tr, y_tr), X_va)
    return oof_c, val_c


def fit_predict_xgb_zte_sqrt_forensic_gpu(X_tr, y_tr, X_va, tw_p=1.40, with_nightly=False, seed_base=36100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=False)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    if with_nightly:
        tr, va = w41._add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    else:
        tr["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_tr)["IS_LUXURY_TRANS"].to_numpy()
        va["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_va)["IS_LUXURY_TRANS"].to_numpy()
        f1 = w37.forensic_abroad_feats(X_tr).drop(columns=["NPERNOC_CLIP20"])
        f2 = w37.forensic_abroad_feats(X_va).drop(columns=["NPERNOC_CLIP20"])
        for c in f1.columns:
            tr[c], va[c] = f1[c].to_numpy(), f2[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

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
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "xgb_d4_zte_sqrt_forensic_tw14_gpu":  lambda Xtr, ytr, Xva: fit_predict_xgb_zte_sqrt_forensic_gpu(Xtr, ytr, Xva, 1.40, False, 36100),
    "xgb_d4_zte_sqrt_forensic_tw125_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_zte_sqrt_forensic_gpu(Xtr, ytr, Xva, 1.25, True,  36200),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
