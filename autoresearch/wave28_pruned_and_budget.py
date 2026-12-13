"""Wave 28: Domain Budget/Package Features + Pruned Prior Models +
CatBoost Langevin/RSM & Lossguide Topology Diversity.

New high-signal domain features discovered in forensic data audit (`budget_and_paq_features`):
  - `N_PAQ_ITEMS` (0..4): monotonic spending gradient 470 -> 1,181 -> 1,704 -> 2,056 EUR!
  - `PAQ_ITEMS_X_NIGHTS`: package breadth * log1p(nights)
  - `N_EMPRESA_PAID` (0..3): company-paid lodging/transport/meals (698 EUR vs 339 EUR self-paid!)
  - `EST_HOTEL_BUDGET`: stars * paid_lodging_nights * (1 + 0.8 * abroad)
  - `EST_FLIGHT_BUDGET`: log1p(DIST_KM) * is_air * (1 - 0.35 * is_lowcost)
  - `HAS_AGENCY_PAQ`: travel agency package booking flag

Models (all evaluated on identical 20 grouped dev folds):
  1. `payer_pruned_v5_lgb`:     Pruned Poisson-prior LGBM + budget/paq + HTE v4
  2. `nightly_v3_pruned_v5_lgb`: Pruned nightly_v3 Ridge-prior LGBM + budget/paq + HTE v4
  4. `cat_d4_rsm_langevin_v5`:  CatBoost d4 + rsm=0.55 + langevin=True + border_count=254 + cross-cats
  5. `cat_lossguide_v5_tw17`:   CatBoost Lossguide (leaf-wise, max_leaves=12) + rsm=0.55 + cross-cats
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave7_clean_nonte as w7
import wave19_rare as w19
import wave20_payer_superstar as w20
import wave21_nightly_v3_rollout as w21
import wave27_pruned_and_cleaned as w27


def budget_and_paq_features(df):
    """Explicit package-breadth, company-payer, and structural hotel/flight budget features."""
    n_paq = sum((df[c] == "Sí").astype(float) for c in ["PAQ_TRANSP", "PAQ_ALOJA", "PAQ_COMBEB", "PAQ_ACT"])
    n_emp = sum(df[c].fillna("").astype(str).str.contains("Empresa").astype(float)
                for c in ["PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT"])
    npernoc = df["NPERNOC"].fillna(0.0).to_numpy(float)
    dom = s7.domain_features(df)
    is_abroad = (df["PAISDEST"] != "España").to_numpy(float)
    is_air = (df["TRANSPRIN"] == "Transporte aéreo").to_numpy(float)
    is_lc = (df["LOW_COST"] == "Sí").to_numpy(float)
    dist = np.nan_to_num(trees.dist_km(df), nan=0.0)
    has_ag_paq = df["RESERV_PAQ"].fillna("").astype(str).str.lower().str.contains("agencia").astype(float)

    return pd.DataFrame({
        "N_PAQ_ITEMS": n_paq.to_numpy(float),
        "PAQ_ITEMS_X_NIGHTS": n_paq.to_numpy(float) * np.log1p(npernoc),
        "N_EMPRESA_PAID": n_emp.to_numpy(float),
        "EST_HOTEL_BUDGET": dom["STARS_NUM"].to_numpy(float) * dom["PAID_LODG_NIGHTS"].to_numpy(float) * (1.0 + 0.8 * is_abroad),
        "EST_FLIGHT_BUDGET": np.log1p(dist) * is_air * (1.0 - 0.35 * is_lc),
        "HAS_AGENCY_PAQ": has_ag_paq.to_numpy(float),
    }, index=df.index)


def _cross_cats(df):
    pais = df["PAISDEST"].fillna("NA").astype(str)
    aloja = df["ALOJAPRIN"].fillna("NA").astype(str)
    return pd.DataFrame({
        "CC_PAIS_ALOJA": pais + "|" + aloja,
        "CC_PAIS_TRANS": pais + "|" + df["TRANSPRIN"].fillna("NA").astype(str),
        "CC_PAQ_PAIS": df["PAQUETE"].fillna("NA").astype(str) + "|" + pais,
        "CC_ALOJA_STARS": aloja + "|" + df["NESTR_PPAL"].fillna("NA").astype(str),
    }, index=df.index)


def prep_pruned_v5(X_tr, y_tr, X_va, with_hte_v4=True, with_cross_cats=False):
    tr, va = w27.prep_pruned_v4(X_tr, y_tr, X_va, with_hte_v4=with_hte_v4)
    b_tr, b_va = budget_and_paq_features(X_tr), budget_and_paq_features(X_va)
    for c in b_tr.columns:
        tr[c] = b_tr[c].to_numpy()
        va[c] = b_va[c].to_numpy()
    if with_cross_cats:
        c_tr, c_va = _cross_cats(X_tr), _cross_cats(X_va)
        for c in c_tr.columns:
            tr[c] = c_tr[c].astype("category")
            va[c] = pd.Categorical(c_va[c], categories=tr[c].cat.categories)
    return tr, va


def fit_predict_payer_pruned_v5_lgb(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = w19._pred_payer_rare(w19._fit_payer_rare(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = w19._pred_payer_rare(w19._fit_payer_rare(X_tr, y_tr), X_va)

    tr, va = prep_pruned_v5(X_tr, y_tr, X_va, with_hte_v4=True, with_cross_cats=False)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    w = np.sqrt(oof_c)
    w = 10.0 * w / w.mean()
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.6,
            n_estimators=1250, learning_rate=0.020, max_depth=4, num_leaves=12,
            min_child_samples=12, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.60, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 20100 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(val_c * model.predict(va))
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_nightly_v3_pruned_v5_lgb(X_tr, y_tr, X_va):
    oof_c, val_c = w21._oof_nightly_v3(X_tr, y_tr, X_va)
    tr, va = prep_pruned_v5(X_tr, y_tr, X_va, with_hte_v4=True, with_cross_cats=False)
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = val_c

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(5):
        model = LGBMRegressor(
            objective="regression", n_estimators=1250, learning_rate=0.020,
            max_depth=4, num_leaves=12, min_child_samples=12, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.60, reg_lambda=10.0, reg_alpha=0.5,
            random_state=trees.RS + 20200 + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr ** 2)
        preds.append(val_c + model.predict(va) * s_va)
    corr = np.maximum(np.mean(preds, axis=0), 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), val_c, corr)


def fit_predict_cat_d4_rsm_langevin_v5(X_tr, y_tr, X_va, tw_p=1.7, seed_base=20500):
    tr, va = prep_pruned_v5(X_tr, y_tr, X_va, with_hte_v4=True, with_cross_cats=True)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3800, learning_rate=0.025,
            depth=4, l2_leaf_reg=5.0, random_strength=1.2, rsm=0.55,
            langevin=True, diffusion_temperature=10000.0, border_count=254,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_lossguide_v5_tw17(X_tr, y_tr, X_va, tw_p=1.7, seed_base=20700):
    tr, va = prep_pruned_v5(X_tr, y_tr, X_va, with_hte_v4=True, with_cross_cats=True)
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for i in range(3):
        model = CatBoostRegressor(
            loss_function=f"Tweedie:variance_power={tw_p}", iterations=3000, learning_rate=0.022,
            grow_policy="Lossguide", max_leaves=12, min_data_in_leaf=15,
            l2_leaf_reg=8.0, random_strength=1.2, rsm=0.55,
            subsample=0.8, random_seed=trees.RS + seed_base + i, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "payer_pruned_v5_lgb":      fit_predict_payer_pruned_v5_lgb,
    "nightly_v3_pruned_v5_lgb": fit_predict_nightly_v3_pruned_v5_lgb,
    "cat_d4_rsm_langevin_v5":   fit_predict_cat_d4_rsm_langevin_v5,
    "cat_lossguide_v5_tw17":    fit_predict_cat_lossguide_v5_tw17,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
