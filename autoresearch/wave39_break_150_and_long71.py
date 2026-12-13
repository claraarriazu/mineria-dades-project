"""Wave 39: Breaking Sub-150.00 20-Fold CV & Driving `long71` Below 515 EUR!

Tests tree models
with our verified `log1p(NPERNOC) + 1.5` scaling and `forensic_abroad_feats`:
  1. `payer_forensic_lgb`:          ZERO-TE Poisson-Payer prior upgraded with `forensic_abroad_feats`
                                    directly inside the Poisson GLM design matrix!
  2. `lgb_d4_logscale_forensic_tw14`: Tweedie p=1.4 on `log_scale` (even less tail downweighting!)
  3. `lgb_d3_logscale_forensic_tw15`: Shallow `depth=3` (`num_leaves=7`) LGBM on `log_scale` for `long71`!
  4. `cat_d4_tailfeat_logscale_tw15`: Upgrades our 24.5%-weight #1 ensemble member (`cat_d4_v3_tailfeat`)
                                      to `log_scale` + `forensic_abroad_feats` + `tw_p=1.5` (no OOF_NIGHTLY!).
  5. `cat_d3_tailfeat_logscale_tw15`: Clean `depth=3` counterpart (no OOF_NIGHTLY, `tw_p=1.5`).
  6. `cat_sqrt_logscale_forensic_d3`: Non-Tweedie `sqrt(y/log_scale)` RMSE CatBoost `d3` + exact `mu^2 + sigma^2`
                                      (zero Tweedie downweighting on `long71`!).
"""

import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import prepare
import struct_7comp as s7
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave20_payer_superstar as w20
import wave22_cat_d5_revolution as w22
import wave32_orthogonal_families as w32
import wave37_logscale_forensic as w37


def _payer_forensic_design(df, cats, fixed_enc, slopes_enc):
    base = w20._payer_rare_v2_design(df, cats, fixed_enc, slopes_enc)
    f = w37.forensic_abroad_feats(df)
    l = w32.luxury_tail_features(df)
    extra = csr_matrix(np.column_stack([
        f["ABROAD_BIZ_SCORE"].to_numpy(float) / 2.0,
        f["IS_DIASPORA_OUT_EU"].to_numpy(float),
        f["IS_RESTO_MUNDO_LONG"].to_numpy(float),
        f["OUT_EU_PAQ"].to_numpy(float),
        f["OUT_EU_HIGH_INGR"].to_numpy(float),
        f["ABROAD_VIVSEC"].to_numpy(float),
        l["IS_LUXURY_TRANS"].to_numpy(float),
        l["PAQ_WITH_NONMARKET"].to_numpy(float),
    ]))
    return hstack([base, extra], format="csr")


def _fit_payer_forensic(train, y_train, alpha=0.003):
    cats = cost_offset.trip_categories(train)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = w37.log_night_scale(train)
    model = PoissonRegressor(alpha=alpha, max_iter=2000, tol=1e-6)
    model.fit(_payer_forensic_design(train, cats, fixed_enc, slopes_enc), y_train / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_forensic(fitted, df):
    model, fixed_enc, slopes_enc = fitted
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(_payer_forensic_design(df, cats, fixed_enc, slopes_enc)) * 200.0 * w37.log_night_scale(df), 10.0)


def fit_predict_payer_forensic_lgb(X_tr, y_tr, X_va, seed_base=31100):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _pred_payer_forensic(_fit_payer_forensic(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = _pred_payer_forensic(_fit_payer_forensic(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    f_tr, f_va = w37.forensic_abroad_feats(X_tr), w37.forensic_abroad_feats(X_va)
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


def fit_predict_lgb_logscale_d(X_tr, y_tr, X_va, tw_p=1.4, max_depth=4, num_leaves=12, n_est=1800, seed_base=31200):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = w37._add_nightly_lux_forensic(tr, va, X_tr, y_tr, X_va)
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)

    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=n_est, learning_rate=0.018, max_depth=max_depth, num_leaves=num_leaves,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_tailfeat_logscale(X_tr, y_tr, X_va, tw_p=1.5, depth=4, iters=3400, seed_base=31400):
    """Upgrades our 24.5%-weight #1 ensemble member (no OOF_NIGHTLY) to log_scale + forensic_abroad_feats."""
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    l_tr, l_va = w32.luxury_tail_features(X_tr), w32.luxury_tail_features(X_va)
    f_tr, f_va = w37.forensic_abroad_feats(X_tr), w37.forensic_abroad_feats(X_va)
    for d1, d2 in [(l_tr, l_va), (f_tr, f_va)]:
        for c in d1.columns:
            tr_c[c], va_c[c] = d1[c].to_numpy(), d2[c].to_numpy()
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)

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


def fit_predict_cat_sqrt_logscale_forensic_d3(X_tr, y_tr, X_va, seed_base=31600):
    """Non-Tweedie sqrt(y/log_scale) RMSE CatBoost d3 + exact OOF mu^2 + sigma^2 (zero Tweedie tail bias!)."""
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = w37._add_nightly_lux_forensic(tr_c, va_c, X_tr, y_tr, X_va)
    s_tr, s_va = w37.log_night_scale(X_tr), w37.log_night_scale(X_va)
    z_tr = np.sqrt(np.maximum(y_tr / s_tr, 0.0))
    w = s_tr ** 2

    oof_z = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m_in = CatBoostRegressor(
            loss_function="RMSE", iterations=2400, learning_rate=0.03,
            depth=3, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base, thread_count=8, verbose=0,
        )
        m_in.fit(tr_c.iloc[itr], z_tr[itr], cat_features=cat_cols, sample_weight=w[itr])
        oof_z[iva] = np.maximum(m_in.predict(tr_c.iloc[iva]), 0.0)
    sigma2 = float(np.average((z_tr - oof_z) ** 2, weights=w))

    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=4200, learning_rate=0.025,
            depth=3, l2_leaf_reg=5.0, random_strength=1.2, subsample=0.8,
            random_seed=trees.RS + seed_base + 10 + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, z_tr, cat_features=cat_cols, sample_weight=w)
        mu_va = np.maximum(model.predict(va_c), 0.0)
        preds.append((mu_va ** 2 + sigma2) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_forensic_lgb":             fit_predict_payer_forensic_lgb,
    "lgb_d4_logscale_forensic_tw14":  lambda Xtr, ytr, Xva: fit_predict_lgb_logscale_d(Xtr, ytr, Xva, 1.4, 4, 12, 1800, 31200),
    "lgb_d3_logscale_forensic_tw15":  lambda Xtr, ytr, Xva: fit_predict_lgb_logscale_d(Xtr, ytr, Xva, 1.5, 3, 7,  2400, 31300),
    "cat_d4_tailfeat_logscale_tw15":  lambda Xtr, ytr, Xva: fit_predict_cat_tailfeat_logscale(Xtr, ytr, Xva, 1.5, 4, 3400, 31400),
    "cat_d3_tailfeat_logscale_tw15":  lambda Xtr, ytr, Xva: fit_predict_cat_tailfeat_logscale(Xtr, ytr, Xva, 1.5, 3, 4500, 31500),
    "cat_sqrt_logscale_forensic_d3":  fit_predict_cat_sqrt_logscale_forensic_d3,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
