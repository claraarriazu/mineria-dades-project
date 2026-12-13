"""Genuinely diverse model families for ETR Travel Spending Prediction.

Focuses on low error correlation with the existing GBDT + Poisson-prior ensemble:
3. poly_krr: Polynomial Kernel Ridge on y / scale with euro weights
4. poisson_poly_kernel: Regularized Poisson log-link on polynomial trip-similarity kernel
5. et_nightly_resid: ExtraTreesRegressor learning residual over cross-fitted fixed+nightly Ridge prior
6. lgb_te_tweedie: LightGBM Tweedie with grouped OOF empirical-Bayes target encoding + domain features
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics.pairwise import polynomial_kernel
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import cost_offset
import fixed_nightly
import prepare
import trees
from geo import dist_km


# ==============================================================================
# 3 & 4. Polynomial Kernel Ridge & Poisson Polynomial Kernel
# ==============================================================================

def _kernel_matrices(X_tr, X_va, degree=2):
    c_tr = cost_offset.trip_categories(X_tr)
    c_va = cost_offset.trip_categories(X_va)
    # Keep core travel + lodging + spending columns for clean trip-similarity kernel
    core = [
        "PAISDEST", "CCAADEST", "PROVDEST", "DESTESP", "MOTIV", "TIPOVIAJ",
        "ALOJAPRIN", "NESTR_PPAL", "TRANSPRIN", "LOW_COST", "AVE",
        "PAQUETE", "PAQ_ALOJA", "PAQ_TRANSP", "PAQ_COMBEB", "PAQ_ACT",
        "ANT_ALOJA", "RESERV_ALOJA", "ANT_TRANSP", "RESERV_TRANSP",
        "PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT",
        "GASTO_PAQ", "GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST",
        "GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO",
        "CCAA_RESIDENCIA", "INGR_HOG", "BLOQUE_ETAPAS",
        "lodging", "journey", "route_booking", "route_payer",
    ]
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=3)
    Z_tr = ohe.fit_transform(c_tr[core])
    Z_va = ohe.transform(c_va[core])

    def num_feats(df):
        n = df["NPERNOC"].to_numpy(float)
        d = np.nan_to_num(dist_km(df), nan=0.0)
        return np.column_stack([
            np.log1p(n),
            np.sqrt(n),
            np.log1p(d / 250.0),
            np.isnan(dist_km(df)).astype(float),
        ])

    sc = StandardScaler()
    N_tr = sc.fit_transform(num_feats(X_tr)) * 1.5
    N_va = sc.transform(num_feats(X_va)) * 1.5
    M_tr = hstack([Z_tr, csr_matrix(N_tr)], format="csr")
    M_va = hstack([Z_va, csr_matrix(N_va)], format="csr")
    K_tr = polynomial_kernel(M_tr, M_tr, degree=degree, gamma=0.05, coef0=1.0)
    K_va = polynomial_kernel(M_va, M_tr, degree=degree, gamma=0.05, coef0=1.0)
    return K_tr, K_va


def fit_predict_poly_krr(X_tr, y_tr, X_va):
    K_tr, K_va = _kernel_matrices(X_tr, X_va, degree=2)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    # Solve (K + alpha * W^-1) a = y/s via sklearn Ridge on kernel features
    # Dual KRR: (W^1/2 K W^1/2 + alpha I) b = W^1/2 (y/s), pred = K_va (W^1/2 b)
    sw = np.sqrt(w)
    A = (K_tr * sw[:, None]) * sw[None, :]
    A[np.diag_indices_from(A)] += 40.0
    rhs = sw * (y_tr / s_tr)
    b = np.linalg.solve(A, rhs)
    pred_rate = K_va @ (sw * b)
    return np.maximum(pred_rate * s_va, 0.0)


def fit_predict_poisson_poly_kernel(X_tr, y_tr, X_va):
    K_tr, K_va = _kernel_matrices(X_tr, X_va, degree=2)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    model = PoissonRegressor(alpha=0.05, max_iter=2000, tol=1e-5)
    model.fit(K_tr, y_tr / (200.0 * s_tr), sample_weight=s_tr**2)
    return np.maximum(model.predict(K_va) * 200.0 * s_va, 0.0)


# ==============================================================================
# 5. ExtraTrees on Fixed+Nightly Residual
# ==============================================================================

def fit_predict_et_nightly_resid(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for tr, va in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[va] = fixed_nightly.predict_components(X_tr.iloc[tr], y_tr[tr], X_tr.iloc[va], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")

    tr, va = trees.booster_features(X_tr, X_va)
    cat_cols = list(tr.select_dtypes("category").columns)
    num_cols = [c for c in tr.columns if c not in cat_cols]
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)
    Z_tr = ohe.fit_transform(tr[cat_cols].astype(object).fillna("NA").astype(str))
    Z_va = ohe.transform(va[cat_cols].astype(object).fillna("NA").astype(str))
    N_tr = tr[num_cols].fillna(-1.0).to_numpy(float)
    N_va = va[num_cols].fillna(-1.0).to_numpy(float)
    M_tr = np.hstack([N_tr, oof_c[:, None], Z_tr])
    M_va = np.hstack([N_va, plain_va[:, None], Z_va])

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    et = ExtraTreesRegressor(
        n_estimators=400, max_features=0.35, min_samples_leaf=5,
        n_jobs=4, random_state=trees.RS,
    )
    et.fit(M_tr, (y_tr - oof_c) / s_tr, sample_weight=w)
    corrected = np.maximum(plain_va + et.predict(M_va) * s_va, 0.0)
    return np.where(fixed_nightly.lodging_disagrees(X_va), plain_va, corrected)


# ==============================================================================
# 6. LightGBM with Grouped OOF Empirical-Bayes Target Encoding + Domain Features
# ==============================================================================

def _add_grouped_te(X_tr, y_tr, X_va, m=15.0):
    """Leak-free grouped OOF empirical-Bayes target encoding of rate = y / scale."""
    s_tr = trees.night_scale(X_tr)
    rate_tr = y_tr / s_tr
    global_mean = float(np.average(rate_tr, weights=s_tr**2))

    def make_keys(df):
        return pd.DataFrame({
            "TE_PROV": df["PROVDEST"].fillna("NA").astype(str),
            "TE_ALOJA": df["ALOJAPRIN"].fillna("NA").astype(str),
            "TE_PAIS_ALOJA_GA": (
                df["PAISDEST"].fillna("NA").astype(str) + "|" +
                df["ALOJAPRIN"].fillna("NA").astype(str) + "|" +
                df["GASTO_ALOJA"].fillna("NA").astype(str)
            ),
            "TE_TRIP_REG": trees.trip_regime(df).astype(str),
            "TE_CCAA_ALOJA": (
                df["CCAADEST"].fillna("NA").astype(str) + "|" +
                df["ALOJAPRIN"].fillna("NA").astype(str)
            ),
        }, index=df.index)

    k_tr = make_keys(X_tr)
    k_va = make_keys(X_va)
    groups = prepare.make_groups(X_tr)

    te_tr = pd.DataFrame(index=X_tr.index)
    te_va = pd.DataFrame(index=X_va.index)
    w_tr = s_tr ** 2

    for col in k_tr.columns:
        oof_col = np.empty(len(X_tr), dtype=float)
        for itr, iva in prepare._folds(groups, 0):
            df_tmp = pd.DataFrame({"k": k_tr[col].iloc[itr].to_numpy(), "r": rate_tr[itr], "w": w_tr[itr]})
            g_sum_wr = df_tmp.groupby("k").apply(lambda g: np.sum(g["r"] * g["w"]), include_groups=False)
            g_sum_w = df_tmp.groupby("k")["w"].sum()
            g_cnt = df_tmp.groupby("k")["w"].count()
            # Smoothed weighted mean
            w_mean_unit = float(np.mean(w_tr[itr]))
            enc = (g_sum_wr + m * w_mean_unit * global_mean) / (g_sum_w + m * w_mean_unit)
            oof_col[iva] = k_tr[col].iloc[iva].map(enc).fillna(global_mean).to_numpy()
        te_tr[col] = oof_col

        # Full train encoding for validation
        df_full = pd.DataFrame({"k": k_tr[col].to_numpy(), "r": rate_tr, "w": w_tr})
        g_sum_wr = df_full.groupby("k").apply(lambda g: np.sum(g["r"] * g["w"]), include_groups=False)
        g_sum_w = df_full.groupby("k")["w"].sum()
        w_mean_unit = float(np.mean(w_tr))
        enc_full = (g_sum_wr + m * w_mean_unit * global_mean) / (g_sum_w + m * w_mean_unit)
        te_va[col] = k_va[col].map(enc_full).fillna(global_mean).to_numpy()

    return te_tr, te_va


def fit_predict_lgb_te_tweedie(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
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


# ==============================================================================
# 7. Normalized Polynomial Kernel Ridge (v2: deg=2 & deg=3)
# ==============================================================================

def fit_predict_poly_krr_v2(X_tr, y_tr, X_va, degree=2, alpha=0.35):
    from sklearn.preprocessing import normalize
    c_tr, c_va = cost_offset.trip_categories(X_tr), cost_offset.trip_categories(X_va)
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
    Z_tr = ohe.fit_transform(c_tr)
    Z_va = ohe.transform(c_va)

    def nf(df):
        n = df["NPERNOC"].to_numpy(float)
        d = np.nan_to_num(dist_km(df), nan=0.0)
        return np.column_stack([
            np.log1p(n), np.sqrt(n), np.log1p(d / 250.0), np.isnan(dist_km(df)).astype(float),
        ])

    sc = StandardScaler()
    N_tr = sc.fit_transform(nf(X_tr)) * 2.0
    N_va = sc.transform(nf(X_va)) * 2.0
    M_tr = normalize(hstack([Z_tr, csr_matrix(N_tr)], format="csr"))
    M_va = normalize(hstack([Z_va, csr_matrix(N_va)], format="csr"))
    K_tr = polynomial_kernel(M_tr, M_tr, degree=degree, gamma=1.0, coef0=1.0)
    K_va = polynomial_kernel(M_va, M_tr, degree=degree, gamma=1.0, coef0=1.0)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    sw = np.sqrt(w)
    A = (K_tr * sw[:, None]) * sw[None, :]
    A[np.diag_indices_from(A)] += alpha
    b = np.linalg.solve(A, sw * (y_tr / s_tr))
    return np.maximum((K_va @ (sw * b)) * s_va, 0.0)


# ==============================================================================
# 8. Target-Encoded Selective Nightly LightGBM + Target-Encoded Payer Cost LightGBM
# ==============================================================================

def fit_predict_lgb_te_nightly(X_tr, y_tr, X_va):
    oof_c = np.empty(len(X_tr), dtype=float)
    for tr, va in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[va] = fixed_nightly.predict_components(X_tr.iloc[tr], y_tr[tr], X_tr.iloc[va], "sqrt")
    plain_va = fixed_nightly.predict_components(X_tr, y_tr, X_va, "sqrt")
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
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


def fit_predict_lgb_te_payer(X_tr, y_tr, X_va):
    from overnight_lab import crossfit_payer_prior, predict_payer_prior
    oof_c, prior = crossfit_payer_prior(X_tr, y_tr)
    val_c = predict_payer_prior(prior, X_va)
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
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


def fit_predict_lgb_te_rmse(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS, trees.RS + 1, trees.RS + 2):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=1200, learning_rate=0.025, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr**2)
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


# ==============================================================================
# 9. XGBoost & HistGradientBoosting with Grouped OOF Target Encoding
# ==============================================================================

def fit_predict_xgb_te_tweedie(X_tr, y_tr, X_va):
    from xgboost import XGBRegressor
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for c in te_tr.columns:
        tr[c] = te_tr[c].to_numpy()
        va[c] = te_va[c].to_numpy()
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    w = (s_tr ** 2) / np.mean(s_tr ** 2)
    preds = []
    for b in range(3):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.6,
            n_estimators=1600, learning_rate=0.015, max_depth=4,
            min_child_weight=1.0, reg_lambda=5.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.6,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=w)
        model.set_params(device="cpu")
        preds.append(model.predict(va))
    return np.maximum(np.mean(preds, axis=0) * s_va, 0.0)


def fit_predict_hgb_te_gamma(X_tr, y_tr, X_va):
    from sklearn.ensemble import HistGradientBoostingRegressor
    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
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


def fit_predict_lgb_te_payer_v2(X_tr, y_tr, X_va):
    """Enhanced Poisson prior (added paid-component & star/trip-type interactions) + TE LightGBM."""
    def cats_v2(trips):
        c = cost_offset.trip_categories(trips)
        c["PAIS_STARS"] = c["PAISDEST"] + "|" + c["NESTR_PPAL"]
        c["PAIS_TIPO"] = c["PAISDEST"] + "|" + c["TIPOVIAJ"]
        c["ALOJA_TIPO"] = c["ALOJAPRIN"] + "|" + c["TIPOVIAJ"]
        c["PAID_ALOJA"] = (trips["GASTO_ALOJA"].eq("Sí") | trips["PAQ_ALOJA"].eq("Sí")).astype(str)
        c["PAID_TRANS"] = (trips["GASTO_TRANS"].eq("Sí") | trips["PAQ_TRANSP"].eq("Sí")).astype(str)
        c["PAIS_PAID_A"] = c["PAISDEST"] + "|" + c["PAID_ALOJA"]
        return c

    def design_v2(trips, cats, fixed, slopes):
        base = cost_offset.design(trips, cats, fixed, slopes)
        payment = np.column_stack([
            trips["PAQ_ALOJA"].eq("Sí"),
            trips["PAGO_ALOJA"].isin(["Empresa", "Empresa e informante"]),
            trips["PAGO_ALOJA"].eq("Informante"),
        ])
        duration = np.log((trips["NPERNOC"].to_numpy(float)[:, None] + 1) / 6)
        return hstack([base, payment * duration], format="csr")

    def fit_p(train, target):
        tc = cats_v2(train)
        fixed = OneHotEncoder(handle_unknown="ignore").fit(tc)
        slopes = OneHotEncoder(handle_unknown="ignore").fit(tc[cost_offset.SLOPES])
        scale = trees.night_scale(train)
        model = PoissonRegressor(alpha=0.004, max_iter=2000, tol=1e-6)
        model.fit(design_v2(train, tc, fixed, slopes), target / (200.0 * scale), sample_weight=scale**2)
        return model, fixed, slopes

    def pred_p(prior, val):
        model, fixed, slopes = prior
        return np.maximum(model.predict(design_v2(val, cats_v2(val), fixed, slopes)) * 200.0 * trees.night_scale(val), 1.0)

    oof_c = np.empty(len(y_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        oof_c[iva] = pred_p(fit_p(X_tr.iloc[itr], y_tr[itr]), X_tr.iloc[iva])
    val_c = pred_p(fit_p(X_tr, y_tr), X_va)

    tr, va = trees.booster_features(X_tr, X_va)
    te_tr, te_va = _add_grouped_te(X_tr, y_tr, X_va, m=15.0)
    for col in te_tr.columns:
        tr[col] = te_tr[col].to_numpy()
        va[col] = te_va[col].to_numpy()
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
