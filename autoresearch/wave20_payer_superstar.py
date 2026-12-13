"""Wave 20: Pushing the 23.6%-Weight `payer_geo_rare` Poisson-Prior Family to the Limit.

Wave 19's `payer_geo_rare_lgb` jumped -2.39 EUR (168.01 -> 165.62 +/- 12.62, lowest fold SD
in the repo) and drove `v11_slsqp` to 151.30 +/- 13.98 (15f=151.15, r100=151.75).

Wave 20 systematically upgrades this #1 diverse family (all 20 grouped dev folds):
  1. `payer_rare_v2_lgb`:   Adds dense, non-sparse terms to the Poisson prior
                            (SOLO_PAID_LODG, HIGH_INC, HIGH_INC*dur, N_GASTO, N_ACTI,
                            IS_FAMILIA_ACTI, ANT_PAQ_SHORT, RESERV_INMOB) + LGBM Tweedie 1.5
                            (`min_child_samples=10, reg_lambda=10`, 5 seeds, ZERO TE).
  2. `payer_rare_v2_tw16`:  Same upgraded Poisson prior + LGBM Tweedie p=1.6 + `geo_v2` context (ZERO TE).
  3. `payer_rare_v2_hte`:   Same upgraded Poisson prior + LGBM Tweedie p=1.5 + Hierarchical EB TE + `geo_v2`.
  4. `payer_rare_a001_lgb`: Lower Poisson alpha=0.0015 (less shrinkage on Crucero/5-star/América) + LGBM (ZERO TE).
  5. `nightly_v3_rare_lgb`: Upgraded Fixed+Nightly Ridge prior (+ rare flags, geo tier, GRADO_SATISF_ISNA,
                            IS_MULTI_STAGE, N_HIGH_SPEND_ACTI) + LGBM residual (`min_child=10`, ZERO TE).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave19_rare as w19


def _payer_rare_v2_design(df, cats, fixed_enc, slopes_enc):
    base = w19._payer_rare_design(df, cats, fixed_enc, slopes_enc)
    dur = np.log((df["NPERNOC"].to_numpy(float) + 1.0) / 6.0)
    solo_paid = ((df["MIEMV"] == 1) & (df["GASTO_ALOJA"] == "Sí")).to_numpy(float)
    high_inc = (df["INGR_HOG"] == "5000 euros o más").to_numpy(float)
    low_inc = df["INGR_HOG"].isin(["Hasta 999 euros", "De 1000 a 1499 euros"]).to_numpy(float)
    n_gasto = (sum((df[c] == "Sí").to_numpy(float) for c in s7.GASTO_COLS) - 3.5) / 2.0
    n_acti = sum((df[c] == "Sí").to_numpy(float) for c in df.columns if c.startswith("ACTI_")) / 5.0
    fam_acti = (df["ACTI_FAMILIA"] == "Sí").to_numpy(float) if "ACTI_FAMILIA" in df.columns else np.zeros(len(df))
    inmob = df["RESERV_ALOJA"].fillna("").str.startswith("En una agencia inmobiliaria").to_numpy(float)
    relig = df["MOTIV"].fillna("").str.startswith("Motivos religiosos").to_numpy(float)

    extra = csr_matrix(np.column_stack([
        solo_paid,
        solo_paid * dur,
        high_inc,
        high_inc * dur,
        low_inc,
        n_gasto,
        n_acti,
        fam_acti,
        inmob,
        relig,
    ]))
    return hstack([base, extra], format="csr")


def _fit_payer_rare_v2(X_tr, y_tr, alpha=0.003):
    cats = cost_offset.trip_categories(X_tr)
    fixed_enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    slopes_enc = OneHotEncoder(handle_unknown="ignore").fit(cats[cost_offset.SLOPES])
    scale = trees.night_scale(X_tr)
    model = PoissonRegressor(alpha=alpha, max_iter=2000, tol=1e-6)
    model.fit(_payer_rare_v2_design(X_tr, cats, fixed_enc, slopes_enc), y_tr / (200.0 * scale), sample_weight=scale ** 2)
    return model, fixed_enc, slopes_enc


def _pred_payer_rare_v2(prior, df):
    model, fixed_enc, slopes_enc = prior
    cats = cost_offset.trip_categories(df)
    return np.maximum(model.predict(_payer_rare_v2_design(df, cats, fixed_enc, slopes_enc)) * 200.0 * trees.night_scale(df), 10.0)


def _fit_payer_v2_runner(X_tr, y_tr, X_va, alpha=0.003, tw_p=1.5, with_ctx=False, with_hte=False, seed_base=10100):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = _pred_payer_rare_v2(_fit_payer_rare_v2(X_tr.iloc[itr], y_tr[itr], alpha=alpha), X_tr.iloc[iva])
    val_c = _pred_payer_rare_v2(_fit_payer_rare_v2(X_tr, y_tr, alpha=alpha), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    adds = [(g_tr, g_va), (r_tr, r_va)]
    if with_ctx:
        adds.append(w15.unsupervised_context_features(X_tr, X_va))
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=tw_p,
            n_estimators=1150, learning_rate=0.022, num_leaves=15,
            min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _nightly_v3_features(trips):
    fixed, nightly = w7._nightly_v2_features(trips)
    g = w15.geo_and_activity_features(trips)
    r = w19.rare_high_spend_flags(trips)
    fixed = fixed.assign(
        GRADO_NA=g["GRADO_SATISF_ISNA"].astype(int).astype(str),
        MULTI_STAGE=g["IS_MULTI_STAGE"].astype(int).astype(str),
        RARE_AGENCY=r["RARE_AGENCY_TR"].astype(int).astype(str),
        FAMILIA=g["IS_FAMILIA_ACTI"].astype(int).astype(str) if "IS_FAMILIA_ACTI" in g else "0",
    )
    nightly = nightly.assign(
        TOUR_TIER=g["DEST_TOURISM_TIER"].astype(int).astype(str),
        RARE_5STAR=r["RARE_5STAR"].astype(int).astype(str),
        HIGH_ACTI=np.minimum(g["N_HIGH_SPEND_ACTI"].to_numpy(int), 4).astype(str),
    )
    return fixed, nightly


def fit_predict_nightly_v3_rare_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt", _nightly_v3_features)
    val_c = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt", _nightly_v3_features)

    tr, va = w16.prep_geo_v2(X_tr, y_tr, X_va, with_hte=False)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c] = r_tr[c].to_numpy()
        va[c] = r_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1100, learning_rate=0.022,
            num_leaves=15, min_child_samples=10, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 10600 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


REGISTRY = {
    "payer_rare_v2_lgb": lambda Xtr, ytr, Xva: _fit_payer_v2_runner(Xtr, ytr, Xva, 0.003, 1.5, False, False, 10100),
    "payer_rare_v2_tw16": lambda Xtr, ytr, Xva: _fit_payer_v2_runner(Xtr, ytr, Xva, 0.003, 1.6, True, False, 10200),
    "payer_rare_v2_hte": lambda Xtr, ytr, Xva: _fit_payer_v2_runner(Xtr, ytr, Xva, 0.003, 1.5, True, True, 10300),
    "payer_rare_a001_lgb": lambda Xtr, ytr, Xva: _fit_payer_v2_runner(Xtr, ytr, Xva, 0.0015, 1.5, False, False, 10400),
    "nightly_v3_rare_lgb": fit_predict_nightly_v3_rare_lgb,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
