"""Wave 37: `log1p(NPERNOC) + 1.5` Target Scaling + Forensic Abroad/Business/Diaspora Features!

Grounded in our forensic dissection of `long71` (20.3% of total squared error, +70.8 EUR bias)
and our 92-column residual scan on abroad trips:
  1. Duration scaling fix (`log_scale = log1p(NPERNOC) + 1.5`): stops `sqrt(NPERNOC + 5)` from
     forcing 1.53x artificial growth between 15-night tourist trips and 42-night VFR stays.
  2. `forensic_abroad_feats(df)`:
     - `ABROAD_BIZ_SCORE`: pools the exact #1-#7 abroad residual drivers (`PAGO_MANUT/ALOJA/TRANS == Empresa`,
       `TIPOVIAJ == Trabajo`, `ACTI_CONGRESOS == Sí`, `RESERV_TRANSP == agencia`, `ANT_* == No procede`)
     - `IS_DIASPORA_OUT_EU`: captures the -512 to -708 EUR diaspora-VFR gap (`PAISNAC != España` outside EU)
     - `IS_RESTO_MUNDO_LONG`, `OUT_EU_PAQ`, `OUT_EU_HIGH_INGR`, `ABROAD_VIVSEC`, `NPERNOC_CLIP20`
  3. Fast 5-fold r0 screen proved a massive -2.87 EUR jump on single-seed LGBM (160.01 -> 157.14)!
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave32_orthogonal_families as w32


def log_night_scale(df):
    return np.log1p(df["NPERNOC"].fillna(0.0).to_numpy(dtype=float)) + 1.5


def forensic_abroad_feats(df):
    is_ab = (df["PAISDEST"] != "España").to_numpy(float)
    out_eu = (~df["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy(float)
    f_born = (df["PAISNAC"] != "España").to_numpy(float)
    n = df["NPERNOC"].fillna(0.0).to_numpy(float)
    emp = sum(df[c].fillna("").astype(str).str.contains("Empresa").to_numpy(float)
              for c in ["PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT"])
    work = (df["TIPOVIAJ"] == "Trabajo").to_numpy(float)
    cong = (df["ACTI_CONGRESOS"] == "Sí").to_numpy(float) if "ACTI_CONGRESOS" in df.columns else np.zeros(len(df))
    ag_tr = df["RESERV_TRANSP"].fillna("").astype(str).str.lower().str.contains("agencia").to_numpy(float)
    noproc = ((df["ANT_ALOJA"] == "No procede") | (df["ANT_TRANSP"] == "No procede")).to_numpy(float)
    ab_biz = is_ab * (emp + work + cong + ag_tr + noproc)
    return pd.DataFrame({
        "ABROAD_BIZ_SCORE": ab_biz,
        "IS_DIASPORA_OUT_EU": out_eu * f_born,
        "IS_RESTO_MUNDO_LONG": ((df["PAISDEST"] == "Resto del mundo") & (df["NPERNOC"] >= 10)).to_numpy(float),
        "OUT_EU_PAQ": out_eu * (df["PAQUETE"] == "Sí").to_numpy(float),
        "OUT_EU_HIGH_INGR": out_eu * (df["INGR_HOG"] == "5000 euros o más").to_numpy(float),
        "ABROAD_VIVSEC": is_ab * (df["VIVSEC"] == "Sí").to_numpy(float),
        "NPERNOC_CLIP20": np.minimum(n, 20.0),
    }, index=df.index)


def _add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va):
    s_tr0, s_va0 = trees.night_scale(X_tr), trees.night_scale(X_va)
    oof_n, val_n = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr["OOF_NIGHTLY_RATE"] = oof_n / s_tr0
    va["OOF_NIGHTLY_RATE"] = val_n / s_va0
    tr["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(oof_n, 0.0))
    va["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(val_n, 0.0))
    tr["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_tr)["IS_LUXURY_TRANS"].to_numpy()
    va["IS_LUXURY_TRANS"] = w32.luxury_tail_features(X_va)["IS_LUXURY_TRANS"].to_numpy()
    f1, f2 = forensic_abroad_feats(X_tr), forensic_abroad_feats(X_va)
    for c in f1.columns:
        tr[c], va[c] = f1[c].to_numpy(), f2[c].to_numpy()
    return tr, va


def fit_predict_lgb_logscale_forensic(X_tr, y_tr, X_va, tw_p=1.7, seed_base=29100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = _add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = log_night_scale(X_tr), log_night_scale(X_va)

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


def fit_predict_xgb_logscale_forensic_gpu(X_tr, y_tr, X_va, tw_p=1.6, with_hte=True, seed_base=29300):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = _add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = log_night_scale(X_tr), log_night_scale(X_va)

    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=1650, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.45,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_logscale_forensic(X_tr, y_tr, X_va, tw_p=1.6, depth=4, iters=3400, seed_base=29500):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = _add_nightly_lux_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = log_night_scale(X_tr), log_night_scale(X_va)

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
    "lgb_d4_logscale_forensic_tw17":     lambda Xtr, ytr, Xva: fit_predict_lgb_logscale_forensic(Xtr, ytr, Xva, 1.7, 29100),
    "lgb_d4_logscale_forensic_tw15":     lambda Xtr, ytr, Xva: fit_predict_lgb_logscale_forensic(Xtr, ytr, Xva, 1.5, 29200),
    "xgb_d4_logscale_forensic_tw16_gpu": lambda Xtr, ytr, Xva: fit_predict_xgb_logscale_forensic_gpu(Xtr, ytr, Xva, 1.6, True,  29300),
    "xgb_d4_zte_logscale_forensic_gpu":  lambda Xtr, ytr, Xva: fit_predict_xgb_logscale_forensic_gpu(Xtr, ytr, Xva, 1.6, False, 29400),
    "cat_d4_logscale_forensic_tw16":     lambda Xtr, ytr, Xva: fit_predict_cat_logscale_forensic(Xtr, ytr, Xva, 1.6, 4, 3400, 29500),
    "cat_d3_logscale_forensic_tw17":     lambda Xtr, ytr, Xva: fit_predict_cat_logscale_forensic(Xtr, ytr, Xva, 1.7, 3, 4500, 29600),
    "cat_d3_logscale_forensic_tw15":     lambda Xtr, ytr, Xva: fit_predict_cat_logscale_forensic(Xtr, ytr, Xva, 1.5, 3, 4500, 29700),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
