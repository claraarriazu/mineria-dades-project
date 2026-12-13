"""Wave 41: Safe `sqrt(NPERNOC + 5)` Extrapolation + `forensic_abroad_feats` (No `NPERNOC > 93` Log-Compression Risk!).

`test.csv` has 2 ultra-long stays (`NPERNOC = 174` and `110`) beyond `train.csv`'s max (`93`),
     where `log1p(NPERNOC) + 1.5` compressed predictions by -232 EUR vs `sqrt(NPERNOC + 5)`.

Wave 41 keeps our proven `forensic_abroad_feats` (without `NPERNOC_CLIP20`) and `OOF_NIGHTLY_V3 + IS_LUXURY_TRANS`
while restoring safe `sqrt(NPERNOC + 5)` scaling across all 4 GBDT/Payer families (20 grouped dev folds):
  1. `payer_sqrt_forensic_lgb`:       Zero-TE Poisson-Payer prior with `forensic_abroad_feats` + `sqrt` scale
  2. `lgb_d4_sqrt_forensic_tw16`:     5-seed LGBM d4 Tweedie 1.6 + `OOF_NIGHTLY_V3` + `forensic_abroad_feats` (`sqrt`)
  3. `xgb_d4_sqrt_forensic_tw15_gpu`: 5-seed GPU XGB d4 Tweedie 1.5 + `gamma=0.1` + `forensic_abroad_feats` (`sqrt`)
  4. `cat_d4_sqrt_forensic_tw16`:     3-seed CatBoost d4 Tweedie 1.6 + `OOF_NIGHTLY_V3` + `forensic_abroad_feats` (`sqrt`)
  5. `cat_d3_sqrt_forensic_tw16`:     3-seed CatBoost d3 Tweedie 1.6 + `OOF_NIGHTLY_V3` + `forensic_abroad_feats` (`sqrt`)
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import prepare
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37
import wave39_break_150_and_long71 as w39


def _add_safe_forensic(tr, va, X_tr, y_tr, X_va):
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_n, val_n = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr["OOF_NIGHTLY_RATE"] = oof_n / s_tr
    va["OOF_NIGHTLY_RATE"] = val_n / s_va
    tr["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(oof_n, 0.0))
    va["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(val_n, 0.0))
    tr["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_tr)["IS_LUXURY_TRANS"].to_numpy()
    va["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_va)["IS_LUXURY_TRANS"].to_numpy()
    f1 = w37.forensic_abroad_feats(X_tr).drop(columns=["NPERNOC_CLIP20"])
    f2 = w37.forensic_abroad_feats(X_va).drop(columns=["NPERNOC_CLIP20"])
    for c in f1.columns:
        tr[c], va[c] = f1[c].to_numpy(), f2[c].to_numpy()
    return tr, va


def _fit_payer_sqrt_forensic(train, y_train, alpha=0.003):
    cats = cost_offset.trip_categories(train)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(train)
    model = PoissonRegressor(alpha=alpha, max_iter=2000, tol=1e-6)
    model.fit(w39._payer_forensic_design(train, cats, fixed_enc, slopes_enc), y_train / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_sqrt_forensic(fitted, df):
    model, fixed_enc, slopes_enc = fitted
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(w39._payer_forensic_design(df, cats, fixed_enc, slopes_enc)) * 200.0 * trees.night_scale(df), 10.0)


def fit_predict_payer_sqrt_forensic_lgb(X_tr, y_tr, X_va, seed_base=33100):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _pred_payer_sqrt_forensic(_fit_payer_sqrt_forensic(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = _pred_payer_sqrt_forensic(_fit_payer_sqrt_forensic(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    f_tr = w37.forensic_abroad_feats(X_tr).drop(columns=["NPERNOC_CLIP20"])
    f_va = w37.forensic_abroad_feats(X_va).drop(columns=["NPERNOC_CLIP20"])
    for d1, d2 in [(g_tr, g_va), (r_tr, r_va), (f_tr, f_va)]:
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1100, learning_rate=0.022, num_leaves=15,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_d4_sqrt_forensic_tw16(X_tr, y_tr, X_va, seed_base=33200):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = _add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.6,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_d4_sqrt_forensic_tw15_gpu(X_tr, y_tr, X_va, seed_base=33300):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = _add_safe_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.5,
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


def fit_predict_cat_sqrt_forensic(X_tr, y_tr, X_va, depth=4, iters=3400, tw_p=1.6, seed_base=33400):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = _add_safe_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=iters, learning_rate=0.025,
            depth=depth, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_sqrt_forensic_lgb":       fit_predict_payer_sqrt_forensic_lgb,
    "lgb_d4_sqrt_forensic_tw16":     fit_predict_lgb_d4_sqrt_forensic_tw16,
    "xgb_d4_sqrt_forensic_tw15_gpu": fit_predict_xgb_d4_sqrt_forensic_tw15_gpu,
    "cat_d4_sqrt_forensic_tw16":     lambda Xtr, ytr, Xva: fit_predict_cat_sqrt_forensic(Xtr, ytr, Xva, 4, 3400, 1.6, 33400),
    "cat_d3_sqrt_forensic_tw16":     lambda Xtr, ytr, Xva: fit_predict_cat_sqrt_forensic(Xtr, ytr, Xva, 3, 4500, 1.6, 33500),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
