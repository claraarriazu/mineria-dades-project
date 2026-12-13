"""Wave 6: Structural 7-Component + Domain-Engineered + Piecewise-Linear Tree Models.

Tests genuinely new modeling directions on the exact 20 grouped dev folds (r=0,1,2,100):
  1. `lgb_domain_hte_tw`: LightGBM Tweedie + domain features (per-capita income,
     solo-household lodging, stars x nights, cruise/yacht/island) + expanded HTE v2.
  2. `lgb_lintree_7comp`: Piecewise-linear LightGBM (`linear_tree=True`) on the
     residual over the 7-component structural GLM (no tree-capping on extreme trips).
  3. `lgb_7comp_ratio`: LightGBM Tweedie multiplicative correction over the 7-component
     structural GLM, fed all 7 individual euro components + domain features + HTE.
  4. `cat_7comp_resid`: CatBoost RMSE residual over the 7-component structural GLM
     with all 7 euro components + domain features + HTE.
  5. `cat_domain_hte_tw`: CatBoost Tweedie 1.5 + domain features + expanded HTE v2.
  6. `xgb_7comp_resid`: XGBoost RMSE residual over the 7-component structural GLM.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare
import struct_7comp as s7
import trees
import wave5_hte

GASTO_COLS = s7.GASTO_COLS


def add_hier_te_v2(X_tr, y_tr, X_va, m_parent=3.0, m_child=12.0):
    """Expanded leak-free grouped OOF Hierarchical Empirical Bayes TE.

    Builds on wave5_hte.add_hier_te by adding economically critical interactions:
      - PAISDEST | INGR_HOG (high-income travelers abroad spend far more)
      - PAISDEST | NESTR_PPAL (hotel star tier by world region)
      - PAISDEST | TRANSPRIN (flight/cruise/car by world region)
      - ALOJAPRIN | SOLO_HH (solo households paying full room/rental)
    """
    base_tr, base_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va, m_parent=m_parent, m_child=10.0)

    s_tr = trees.night_scale(X_tr)
    rate_tr = y_tr / s_tr
    w_tr = s_tr ** 2
    global_mean = float(np.average(rate_tr, weights=w_tr))

    def make_extra_keys(df):
        pais = df["PAISDEST"].fillna("NA").astype(str)
        solo = (df["MIEMV"] == 1).astype(str)
        return pd.DataFrame({
            "PARENT_PAIS": pais,
            "HTE_PAIS_INGR": pais + "|" + df["INGR_HOG"].fillna("NA").astype(str),
            "HTE_PAIS_STARS": pais + "|" + df["NESTR_PPAL"].fillna("NA").astype(str),
            "HTE_PAIS_TRANS": pais + "|" + df["TRANSPRIN"].fillna("NA").astype(str),
            "HTE_ALOJA_SOLO": df["ALOJAPRIN"].fillna("NA").astype(str) + "|" + solo,
        }, index=df.index)

    k_tr = make_extra_keys(X_tr)
    k_va = make_extra_keys(X_va)
    extra_cols = ["HTE_PAIS_INGR", "HTE_PAIS_STARS", "HTE_PAIS_TRANS", "HTE_ALOJA_SOLO"]
    groups = prepare.make_groups(X_tr)

    def _fit_map(df_k, r, w):
        w_unit = float(np.mean(w))
        tmp_p = pd.DataFrame({"p": df_k["PARENT_PAIS"].to_numpy(), "wr": r * w, "w": w})
        p_map = (tmp_p.groupby("p")["wr"].sum() + m_parent * w_unit * global_mean) / (
            tmp_p.groupby("p")["w"].sum() + m_parent * w_unit
        )
        cmaps = {}
        for col in extra_cols:
            if col == "HTE_ALOJA_SOLO":
                tmp = pd.DataFrame({"k": df_k[col].to_numpy(), "wr": r * w, "w": w})
                enc = (tmp.groupby("k")["wr"].sum() + m_child * w_unit * global_mean) / (
                    tmp.groupby("k")["w"].sum() + m_child * w_unit
                )
                cmaps[col] = (enc, None)
            else:
                tmp = pd.DataFrame({"k": df_k[col].to_numpy(), "p": df_k["PARENT_PAIS"].to_numpy(), "wr": r * w, "w": w})
                kp = tmp.groupby("k")["p"].first().map(p_map).fillna(global_mean)
                enc = (tmp.groupby("k")["wr"].sum() + m_child * w_unit * kp) / (
                    tmp.groupby("k")["w"].sum() + m_child * w_unit
                )
                cmaps[col] = (enc, p_map)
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


def _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0):
    """Build enriched booster features: base + domain + HTE v2 (+ optional 7-comp GLM)."""
    tr, va = trees.booster_features(X_tr, X_va)
    dom_tr = s7.domain_features(X_tr)
    dom_va = s7.domain_features(X_va)
    hte_tr, hte_va = add_hier_te_v2(X_tr, y_tr, X_va)

    for df_add_tr, df_add_va in [(dom_tr, dom_va), (hte_tr, hte_va)]:
        for c in df_add_tr.columns:
            tr[c] = df_add_tr[c].to_numpy()
            va[c] = df_add_va[c].to_numpy()

    oof_tot = va_tot = None
    if with_7comp:
        oof_tot, oof_comps, va_tot, va_comps = s7.oof_glm_7comp(X_tr, y_tr, X_va, alpha=alpha_glm)
        tr["STRUCT_7COMP_TOT"] = oof_tot
        va["STRUCT_7COMP_TOT"] = va_tot
        tr["STRUCT_7COMP_RATE"] = oof_tot / trees.night_scale(X_tr)
        va["STRUCT_7COMP_RATE"] = va_tot / trees.night_scale(X_va)
        for c in GASTO_COLS:
            tr[f"COMP_{c}"] = oof_comps[c]
            va[f"COMP_{c}"] = va_comps[c]

    return tr, va, oof_tot, va_tot


def fit_predict_lgb_domain_hte_tw(X_tr, y_tr, X_va):
    tr, va, _, _ = _assemble_features(X_tr, y_tr, X_va, with_7comp=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_lgb_7comp_tw(X_tr, y_tr, X_va):
    """LightGBM Tweedie with 7-component GLM predictions + domain features + HTE v2."""
    tr, va, _, _ = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1100, learning_rate=0.022, num_leaves=15,
            min_child_samples=22, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=8.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_lgb_lintree_7comp(X_tr, y_tr, X_va):
    """Piecewise-linear LightGBM (`linear_tree=True`) on residual over 7-comp GLM.

    Each leaf fits a regularized linear model in numeric features (NPERNOC, DIST_KM,
    STRUCT_7COMP_TOT, 7 components, HTE), preventing tree-capping on extreme trips.
    """
    tr, va, oof_tot, va_tot = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    resid_tr = (y_tr - oof_tot) / s_tr
    preds = []
    for seed in (trees.RS + 10, trees.RS + 11):
        model = LGBMRegressor(
            objective="regression",
            linear_tree=True,
            linear_lambda=15.0,
            n_estimators=650, learning_rate=0.02, num_leaves=10,
            max_depth=4, min_child_samples=35,
            subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=1.0,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, resid_tr, sample_weight=s_tr ** 2)
        preds.append(va_tot + model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_7comp_ratio(X_tr, y_tr, X_va):
    """Multiplicative Tweedie ratio correction over 7-component structural GLM."""
    tr, va, oof_tot, va_tot = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    base_tr = np.maximum(oof_tot, 40.0)
    base_va = np.maximum(va_tot, 40.0)
    w = np.sqrt(base_tr)
    w = 10.0 * w / w.mean()
    preds = []
    for seed in (trees.RS + 20, trees.RS + 21, trees.RS + 22):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=900, learning_rate=0.022, num_leaves=15,
            min_child_samples=22, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.50, reg_lambda=8.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / base_tr, sample_weight=w)
        preds.append(base_va * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def _cat_prep(tr, va):
    tr_c, va_c = tr.copy(), va.copy()
    cat_cols = list(tr_c.select_dtypes(include="category").columns)
    for c in cat_cols:
        tr_c[c] = tr_c[c].astype(object).fillna("NA").astype(str)
        va_c[c] = va_c[c].astype(object).fillna("NA").astype(str)
    return tr_c, va_c, cat_cols


def fit_predict_cat_7comp_resid(X_tr, y_tr, X_va):
    """CatBoost RMSE learning residual over 7-component structural GLM."""
    tr, va, oof_tot, va_tot = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    tr_c, va_c, cat_cols = _cat_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    resid_tr = (y_tr - oof_tot) / s_tr
    preds = []
    for seed in (trees.RS + 30, trees.RS + 31):
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=1800, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=seed, thread_count=4, verbose=0,
        )
        model.fit(tr_c, resid_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(va_tot + model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_domain_hte_tw(X_tr, y_tr, X_va):
    """CatBoost Tweedie 1.5 with domain features + HTE v2 + 7-comp features."""
    tr, va, _, _ = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    tr_c, va_c, cat_cols = _cat_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 40, trees.RS + 41):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2000, learning_rate=0.03,
            depth=6, l2_leaf_reg=8.0, random_strength=1.5,
            subsample=0.8, random_seed=seed, thread_count=4, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_7comp_resid(X_tr, y_tr, X_va):
    """XGBoost RMSE residual over 7-component structural GLM."""
    tr, va, oof_tot, va_tot = _assemble_features(X_tr, y_tr, X_va, with_7comp=True, alpha_glm=35.0)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    resid_tr = (y_tr - oof_tot) / s_tr
    preds = []
    for seed in (trees.RS + 50, trees.RS + 51):
        model = XGBRegressor(
            objective="reg:squarederror", enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1000, learning_rate=0.022, max_depth=4,
            min_child_weight=25, subsample=0.75, colsample_bytree=0.5,
            reg_lambda=10.0, reg_alpha=1.0,
            random_state=seed, n_jobs=2,
        )
        model.fit(tr, resid_tr, sample_weight=s_tr ** 2)
        preds.append(va_tot + model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_domain_hte_tw": fit_predict_lgb_domain_hte_tw,
    "lgb_7comp_tw": fit_predict_lgb_7comp_tw,
    "lgb_lintree_7comp": fit_predict_lgb_lintree_7comp,
    "lgb_7comp_ratio": fit_predict_lgb_7comp_ratio,
    "cat_7comp_resid": fit_predict_cat_7comp_resid,
    "cat_domain_hte_tw": fit_predict_cat_domain_hte_tw,
    "xgb_7comp_resid": fit_predict_xgb_7comp_resid,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
