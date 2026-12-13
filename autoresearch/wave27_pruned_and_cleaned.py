"""Wave 27: Data Cleaning (Train-Fold Dedupe Weighting) + Aggressive Noise-Feature Pruning +
Missing High-Residual HTE Interactions + Extreme-Trip Predictor-Weighted Specialists.

Findings from the feature audit:
  1. Noise pruning: 86 of 145 features had <0.05% split gain (mostly sparse `ACTI_*`, `PAQ_*`,
     demographics) and diluted colsample / CatBoost rsm. We build a clean
     ~50-feature high-signal feature set (`prep_pruned_v4`) dropping pure-noise columns while
     retaining all top predictors + domain + ordinals + `v3` context + rare high-spend flags.
  2. Missing residual interactions (`add_hier_te_v4`): adds the exact 4 pairwise interactions
     with largest residual variance (`PAISDEST|INGR_HOG`, `PAISDEST|NESTR_PPAL`,
     `ALOJAPRIN|INGR_HOG`, `MOTIV|ALOJAPRIN`) using leak-free grouped OOF Hierarchical EB TE.
  3. Data cleaning (`dedupe_train_weights`): 536 duplicated dev rows (mean 128 EUR vs 557 EUR
     unique) get 2x-5x training weight; we test `1 / group_size` inverse-group-size weighting
     strictly inside training folds (never touching validation rows).
  4. Extreme-trip predictor-weighted specialists (`tail_sample_weights`): upweights international,
     outside-EU, package, and market-lodging trips strictly using predictors X (zero leakage)
     so trees dedicate more splits to the top-10% tail that causes 61.5% of squared error.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19

# Clean core raw columns: drops pure-noise demographics, redundant ACTI_*, sparse PAQ_*, etc.
CORE_RAW_COLS = [
    "PAISDEST", "CCAADEST", "PROVDEST", "MOTIV", "TIPOVIAJ", "NPERNOC",
    "ALOJAPRIN", "NESTR_PPAL", "TRANSPRIN", "LOW_COST", "AVE",
    "PAQUETE", "ANT_TRANSP", "RESERV_TRANSP", "ANT_ALOJA", "RESERV_ALOJA",
    "PAGO_ALOJA", "PAGO_TRANS",
    "GASTO_PAQ", "GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST",
    "GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO",
    "GRADO_SATISF", "FIDELIDAD_DEST", "BLOQUE_ETAPAS",
    "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS", "MH", "INGR_HOG",
    "EDAD", "NIVELEST", "RELAECON", "SITPROF",
    "CCAA_RESIDENCIA", "TAMAMU", "URBA",
    "VIAJA_SOLO", "VIAJA_PAREJA", "VIAJA_HIJOS", "VIAJA_AMIGOS",
]


def add_hier_te_v4(X_tr, y_tr, X_va, m_parent=3.0, m_child=12.0):
    """Base 5 HTE keys + the 4 largest remaining residual interactions in v15."""
    base_tr, base_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va, m_parent=m_parent, m_child=10.0)

    s_tr = trees.night_scale(X_tr)
    rate_tr = y_tr / s_tr
    w_tr = s_tr ** 2
    global_mean = float(np.average(rate_tr, weights=w_tr))

    def make_keys(df):
        pais = df["PAISDEST"].fillna("NA").astype(str)
        aloja = df["ALOJAPRIN"].fillna("NA").astype(str)
        ingr = df["INGR_HOG"].fillna("NA").astype(str)
        return pd.DataFrame({
            "PARENT_PAIS": pais,
            "HTE4_PAIS_INGR": pais + "|" + ingr,
            "HTE4_PAIS_STARS": pais + "|" + df["NESTR_PPAL"].fillna("NA").astype(str),
            "HTE4_ALOJA_INGR": aloja + "|" + ingr,
            "HTE4_MOTIV_ALOJA": df["MOTIV"].fillna("NA").astype(str) + "|" + aloja,
        }, index=df.index)

    k_tr, k_va = make_keys(X_tr), make_keys(X_va)
    extra_cols = ["HTE4_PAIS_INGR", "HTE4_PAIS_STARS", "HTE4_ALOJA_INGR", "HTE4_MOTIV_ALOJA"]
    groups = prepare.make_groups(X_tr)

    def _fit_map(df_k, r, w):
        w_unit = float(np.mean(w))
        tmp_p = pd.DataFrame({"p": df_k["PARENT_PAIS"].to_numpy(), "wr": r * w, "w": w})
        p_map = (tmp_p.groupby("p")["wr"].sum() + m_parent * w_unit * global_mean) / (
            tmp_p.groupby("p")["w"].sum() + m_parent * w_unit
        )
        cmaps = {}
        for col in extra_cols:
            if col.startswith("HTE4_PAIS"):
                tmp = pd.DataFrame({"k": df_k[col].to_numpy(), "p": df_k["PARENT_PAIS"].to_numpy(), "wr": r * w, "w": w})
                kp = tmp.groupby("k")["p"].first().map(p_map).fillna(global_mean)
                enc = (tmp.groupby("k")["wr"].sum() + m_child * w_unit * kp) / (
                    tmp.groupby("k")["w"].sum() + m_child * w_unit
                )
                cmaps[col] = (enc, p_map)
            else:
                tmp = pd.DataFrame({"k": df_k[col].to_numpy(), "wr": r * w, "w": w})
                enc = (tmp.groupby("k")["wr"].sum() + m_child * w_unit * global_mean) / (
                    tmp.groupby("k")["w"].sum() + m_child * w_unit
                )
                cmaps[col] = (enc, None)
        return p_map, cmaps

    def _apply_map(df_k, p_map, cmaps):
        out = pd.DataFrame(index=df_k.index)
        p_vals = df_k["PARENT_PAIS"].map(p_map).fillna(global_mean).to_numpy()
        for col, (enc, pm) in cmaps.items():
            fb = p_vals if pm is not None else np.full(len(df_k), global_mean)
            m = df_k[col].map(enc).to_numpy(dtype=float)
            out[col] = np.where(np.isfinite(m), m, fb)
        return out

    ex_tr = pd.DataFrame(index=X_tr.index, columns=extra_cols, dtype=float)
    for itr, iva in prepare._folds(groups, 0):
        pm, cm = _fit_map(k_tr.iloc[itr], rate_tr[itr], w_tr[itr])
        ex_tr.iloc[iva] = _apply_map(k_tr.iloc[iva], pm, cm).to_numpy()
    pm_full, cm_full = _fit_map(k_tr, rate_tr, w_tr)
    ex_va = _apply_map(k_va, pm_full, cm_full)
    return pd.concat([base_tr, ex_tr], axis=1), pd.concat([base_va, ex_va], axis=1)


def prep_pruned_v4(X_tr, y_tr, X_va, with_hte_v4=True):
    """Pruned ~70-feature high-signal frame (drops ~75 near-zero-gain noise columns)."""
    tr_all, va_all = trees.booster_features(X_tr, X_va)
    keep_base = [c for c in CORE_RAW_COLS if c in tr_all.columns] + ["LODGING_REGIME", "DIST_KM", "TRIP_REGIME"]
    tr = tr_all[keep_base].copy()
    va = va_all[keep_base].copy()

    # High-signal engineered features only
    d_tr = s7.domain_features(X_tr)[["INGR_MID", "INGR_PER_CAPITA", "SOLO_PAID_LODG", "PAID_LODG_NIGHTS", "STARS_NUM", "STARS_X_NIGHTS", "N_GASTO", "N_ACTI"]]
    d_va = s7.domain_features(X_va)[["INGR_MID", "INGR_PER_CAPITA", "SOLO_PAID_LODG", "PAID_LODG_NIGHTS", "STARS_NUM", "STARS_X_NIGHTS", "N_GASTO", "N_ACTI"]]
    o_tr = survey_ordinals.ordinal_features(X_tr)[["ANT_ALOJA_LOGDAYS", "ANT_TRANSP_LOGDAYS", "ANT_MAX_LOGDAYS", "TAMAMU_ORD", "NIVELEST_ORD", "N_ACTI_PER_DAY"]]
    o_va = survey_ordinals.ordinal_features(X_va)[["ANT_ALOJA_LOGDAYS", "ANT_TRANSP_LOGDAYS", "ANT_MAX_LOGDAYS", "TAMAMU_ORD", "NIVELEST_ORD", "N_ACTI_PER_DAY"]]
    g_tr = w15.geo_and_activity_features(X_tr)[["ORIGIN_GDP_PC", "DEST_TOURISM_TIER", "SAME_CCAA", "SEA_CROSSING", "TRAVEL_PARTY_FRAC", "ADULT_FRAC", "GRADO_SATISF_ISNA", "IS_MULTI_STAGE", "N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI"]]
    g_va = w15.geo_and_activity_features(X_va)[["ORIGIN_GDP_PC", "DEST_TOURISM_TIER", "SAME_CCAA", "SEA_CROSSING", "TRAVEL_PARTY_FRAC", "ADULT_FRAC", "GRADO_SATISF_ISNA", "IS_MULTI_STAGE", "N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI"]]
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)

    adds = [(d_tr, d_va), (o_tr, o_va), (g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va)]
    if with_hte_v4:
        adds.append(add_hier_te_v4(X_tr, y_tr, X_va))
    else:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))

    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return tr, va


def dedupe_train_weights(X_tr):
    """Inverse group-size weight (1 / group_size) so duplicated training rows don't get 2x-5x weight."""
    g = prepare.make_groups(X_tr)
    vc = pd.Series(g).value_counts()
    return 1.0 / pd.Series(g).map(vc).to_numpy(dtype=float)


def tail_predictor_weights(X_tr):
    """Pure predictor-based tail emphasis (zero target leakage) for extreme-trip specialists."""
    is_abroad = (X_tr["PAISDEST"] != "España").to_numpy(float)
    is_out_eu = (~X_tr["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy(float)
    is_paq = (X_tr["PAQUETE"] == "Sí").to_numpy(float)
    is_mkt = (~X_tr["ALOJAPRIN"].isin(trees.NON_MARKET)).to_numpy(float)
    return 1.0 + 1.5 * is_abroad + 2.5 * is_out_eu + 1.2 * is_paq + 0.5 * is_mkt


def fit_predict_lgb_pruned_v4_tw18(X_tr, y_tr, X_va, use_dedupe=False, use_tail=False, seed_base=19100):
    tr, va = prep_pruned_v4(X_tr, y_tr, X_va, with_hte_v4=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_dedupe:
        w = w * dedupe_train_weights(X_tr)
    if use_tail:
        w = w * tail_predictor_weights(X_tr)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.8,
            n_estimators=1800, learning_rate=0.018, max_depth=4, num_leaves=12,
            min_child_samples=15, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.60, reg_lambda=8.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_pruned_d4_tw17(X_tr, y_tr, X_va, tw_p=1.7, use_dedupe=False, use_tail=False, seed_base=19500):
    tr, va = prep_pruned_v4(X_tr, y_tr, X_va, with_hte_v4=True)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_dedupe:
        w = w * dedupe_train_weights(X_tr)
    if use_tail:
        w = w * tail_predictor_weights(X_tr)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3600, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=w)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_pruned_v4_tw17(X_tr, y_tr, X_va, use_dedupe=False, seed_base=19800):
    tr, va = prep_pruned_v4(X_tr, y_tr, X_va, with_hte_v4=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = s_tr ** 2
    if use_dedupe:
        w = w * dedupe_train_weights(X_tr)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            n_estimators=1650, learning_rate=0.015, max_depth=4,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.60,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_pruned_v4_tw18":        lambda Xtr, ytr, Xva: fit_predict_lgb_pruned_v4_tw18(Xtr, ytr, Xva, False, False, 19100),
    "lgb_pruned_v4_dedupe_tw18": lambda Xtr, ytr, Xva: fit_predict_lgb_pruned_v4_tw18(Xtr, ytr, Xva, True,  False, 19200),
    "lgb_pruned_v4_tail_tw18":   lambda Xtr, ytr, Xva: fit_predict_lgb_pruned_v4_tw18(Xtr, ytr, Xva, False, True,  19300),
    "xgb_pruned_v4_tw17":        lambda Xtr, ytr, Xva: fit_predict_xgb_pruned_v4_tw17(Xtr, ytr, Xva, False, 19800),
    "cat_pruned_d4_v4_tw17":     lambda Xtr, ytr, Xva: fit_predict_cat_pruned_d4_tw17(Xtr, ytr, Xva, 1.7, False, False, 19500),
    "cat_pruned_d4_dedupe_tw17": lambda Xtr, ytr, Xva: fit_predict_cat_pruned_d4_tw17(Xtr, ytr, Xva, 1.7, True,  False, 19600),
    "cat_pruned_d4_tail_tw17":   lambda Xtr, ytr, Xva: fit_predict_cat_pruned_d4_tw17(Xtr, ytr, Xva, 1.7, False, True,  19700),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
