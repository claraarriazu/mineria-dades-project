"""Wave 5: Hierarchical Empirical Bayes Target Encoding (fixes international shrinkage bias).

Instead of shrinking rare international interactions (e.g. América|Hotel|Sí) toward
the global mean (88% Spain), shrinks each interaction toward its parent PAISDEST mean.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

import diverse_models
import fixed_nightly
import prepare
import trees
import wave4_models


def add_hier_te(X_tr, y_tr, X_va, m_parent=3.0, m_child=10.0):
    """Leak-free grouped OOF hierarchical empirical-Bayes target encoding of y / scale."""
    s_tr = trees.night_scale(X_tr)
    rate_tr = y_tr / s_tr
    w_tr = s_tr ** 2
    global_mean = float(np.average(rate_tr, weights=w_tr))

    def make_keys(df):
        pais = df["PAISDEST"].fillna("NA").astype(str)
        return pd.DataFrame({
            "PARENT_PAIS": pais,
            "HTE_PROV": df["PROVDEST"].fillna("NA").astype(str),
            "HTE_ALOJA": df["ALOJAPRIN"].fillna("NA").astype(str),
            "HTE_PAIS_ALOJA_GA": (
                pais + "|" +
                df["ALOJAPRIN"].fillna("NA").astype(str) + "|" +
                df["GASTO_ALOJA"].fillna("NA").astype(str)
            ),
            "HTE_TRIP_REG": trees.trip_regime(df).astype(str),
            "HTE_CCAA_ALOJA": (
                df["CCAADEST"].fillna("NA").astype(str) + "|" +
                df["ALOJAPRIN"].fillna("NA").astype(str)
            ),
        }, index=df.index)

    k_tr = make_keys(X_tr)
    k_va = make_keys(X_va)
    groups = prepare.make_groups(X_tr)

    def _fit_hier_map(df_k, r, w):
        w_unit = float(np.mean(w))
        # 1. Parent PAISDEST smoothed mean
        tmp_p = pd.DataFrame({"p": df_k["PARENT_PAIS"].to_numpy(), "wr": r * w, "w": w})
        p_wr = tmp_p.groupby("p")["wr"].sum()
        p_w = tmp_p.groupby("p")["w"].sum()
        p_map = (p_wr + m_parent * w_unit * global_mean) / (p_w + m_parent * w_unit)

        child_maps = {}
        for col in ["HTE_PROV", "HTE_ALOJA", "HTE_PAIS_ALOJA_GA", "HTE_TRIP_REG", "HTE_CCAA_ALOJA"]:
            if col == "HTE_ALOJA":
                # Shrink ALOJAPRIN toward global_mean (spans all PAISDEST)
                tmp = pd.DataFrame({"k": df_k[col].to_numpy(), "wr": r * w, "w": w})
                g_wr = tmp.groupby("k")["wr"].sum()
                g_w = tmp.groupby("k")["w"].sum()
                child_maps[col] = ((g_wr + m_child * w_unit * global_mean) / (g_w + m_child * w_unit), None)
            else:
                # Shrink toward each key's parent PAISDEST mean!
                tmp = pd.DataFrame({
                    "k": df_k[col].to_numpy(),
                    "p": df_k["PARENT_PAIS"].to_numpy(),
                    "wr": r * w,
                    "w": w,
                })
                g_wr = tmp.groupby("k")["wr"].sum()
                g_w = tmp.groupby("k")["w"].sum()
                # Parent mean per key (mode/first parent)
                k_parent = tmp.groupby("k")["p"].first().map(p_map).fillna(global_mean)
                enc = (g_wr + m_child * w_unit * k_parent) / (g_w + m_child * w_unit)
                child_maps[col] = (enc, p_map)
        return p_map, child_maps

    def _apply_hier_map(df_k, p_map, child_maps):
        out = pd.DataFrame(index=df_k.index)
        p_vals = df_k["PARENT_PAIS"].map(p_map).fillna(global_mean).to_numpy()
        for col, (enc, pm) in child_maps.items():
            fallback = p_vals if pm is not None else np.full(len(df_k), global_mean)
            mapped = df_k[col].map(enc).to_numpy(dtype=float)
            out[col] = np.where(np.isfinite(mapped), mapped, fallback)
        return out

    # Grouped inner OOF for X_tr
    te_tr = pd.DataFrame(index=X_tr.index, columns=["HTE_PROV", "HTE_ALOJA", "HTE_PAIS_ALOJA_GA", "HTE_TRIP_REG", "HTE_CCAA_ALOJA"], dtype=float)
    for itr, iva in prepare._folds(groups, 0):
        pm, cm = _fit_hier_map(k_tr.iloc[itr], rate_tr[itr], w_tr[itr])
        te_tr.iloc[iva] = _apply_hier_map(k_tr.iloc[iva], pm, cm).to_numpy()

    # Full X_tr map for X_va
    pm_full, cm_full = _fit_hier_map(k_tr, rate_tr, w_tr)
    te_va = _apply_hier_map(k_va, pm_full, cm_full)
    return te_tr, te_va


def fit_predict_lgb_hte_tweedie(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_lgb_hte_payer_v2(X_tr, y_tr, X_va):
    oof_c, prior = wave4_models.crossfit_payer_v2_prior(X_tr, y_tr)
    val_c = wave4_models.predict_payer_v2_prior(prior, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    weights = np.sqrt(oof_c)
    w = 10.0 * weights / weights.mean()
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1000, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / oof_c, sample_weight=w)
        preds.append(model.predict(va))
    return np.maximum(val_c * np.mean(preds, axis=0), 0.0)


def fit_predict_cat_hte_tw(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    cats = list(tr.select_dtypes("category").columns)
    for frame in (tr, va):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5",
            iterations=1800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2, cat_features=cats)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_cat_hte_rmse(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    cats = list(tr.select_dtypes("category").columns)
    for frame in (tr, va):
        for column in cats:
            frame[column] = frame[column].astype(object).fillna("NA").astype(str)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0, allow_writing_files=False,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2, cat_features=cats)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_xgb_hte_tweedie(X_tr, y_tr, X_va):
    from xgboost import XGBRegressor
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.6,
            n_estimators=1600, learning_rate=0.015, max_depth=4,
            min_child_weight=12, reg_lambda=5.0,
            subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        model.set_params(device="cpu")
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_lgb_hte_nightly(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = fixed_nightly.predict_components(X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    tr["EXPECTED_COST"] = oof_c
    va["EXPECTED_COST"] = plain_va
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=1000, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, (y_tr - oof_c) / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    corrected = np.maximum(plain_va + np.mean(preds, axis=0) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)


def fit_predict_hgb_hte_gamma(X_tr, y_tr, X_va):
    from sklearn.ensemble import HistGradientBoostingRegressor
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = add_hier_te(X_tr, y_tr, X_va)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    cat_mask = [tr[c].dtype.name == "category" for c in tr.columns]
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 100):
        model = HistGradientBoostingRegressor(
            loss="gamma", max_iter=800, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=5.0, max_features=0.6,
            categorical_features=cat_mask, random_state=seed,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)
