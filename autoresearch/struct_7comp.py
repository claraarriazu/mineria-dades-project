"""7-Component Structural Additive Models for ETR Travel Spending.

Models the exact ETR accounting identity:
    GASTOFI_TOTAL = sum_{c in 7 categories} I[GASTO_c == "Sí"] * G_c(X)
where each component (PAQ, ALOJA, TRANS, BAREST, ACT, BIENDUR, RESTO) has its
own economically motivated duration scaling and feature subspace.

Provides:
  1. `fit_predict_glm_7comp`: fast regularized sparse 7-component additive Ridge
     returning total prediction + 7 component estimates.
  2. `domain_features`: reusable domain-engineered numerical/categorical features
     (per-capita income, solo household lodging, cost-sharing proxy, GASTO bitmask,
     activity counts, island/cruise/yacht/long-haul flags).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_offset
import prepare
import trees
from geo import dist_km

GASTO_COLS = [
    "GASTO_PAQ",
    "GASTO_ALOJA",
    "GASTO_TRANS",
    "GASTO_BAREST",
    "GASTO_ACT",
    "GASTO_BIENDUR",
    "GASTO_RESTO",
]

INGR_MAP = {
    "Hasta 999 euros": 750.0,
    "De 1000 a 1499 euros": 1250.0,
    "De 1500 a 2499 euros": 2000.0,
    "De 2500 a 3499 euros": 3000.0,
    "De 3500 a 4999 euros": 4250.0,
    "5000 euros o más": 6500.0,
}

STARS_MAP = {
    "1 estrella": 1.0,
    "2 estrellas": 2.0,
    "3 estrellas": 3.0,
    "4 estrellas": 4.0,
    "5 estrellas": 5.0,
}

ISLAND_PROVS = {
    "Balears (Illes)",
    "Palmas (Las)",
    "Santa Cruz de Tenerife",
    "Ceuta",
    "Melilla",
}


def domain_features(df):
    """Pure row-wise domain features (zero target leakage)."""
    out = pd.DataFrame(index=df.index)
    n = df["NPERNOC"].to_numpy(float)
    days = n + 1.0
    miem = np.maximum(df["MIEMV"].to_numpy(float), 1.0)
    miem15 = np.maximum(df["MIEMV_15MAS"].to_numpy(float), 1.0)

    # Income & per-capita economic capacity
    ingr_mid = df["INGR_HOG"].map(INGR_MAP).fillna(2500.0).to_numpy(float)
    out["INGR_MID"] = ingr_mid
    out["INGR_PER_CAPITA"] = ingr_mid / np.sqrt(miem)
    out["INGR_PER_ADULT"] = ingr_mid / miem15
    out["IS_HIGH_INC"] = (df["INGR_HOG"] == "5000 euros o más").astype(float)
    out["IS_SOLO_HH"] = (df["MIEMV"] == 1).astype(float)
    out["IS_SOLO_TRIP"] = (df["VIAJA_SOLO"] == "Sí").astype(float)

    # Cost-sharing proxy: solo household paying for market lodging pays 100% of room/rental
    paid_aloja = (df["GASTO_ALOJA"] == "Sí").to_numpy(float)
    is_market = (~df["ALOJAPRIN"].isin(trees.NON_MARKET)).to_numpy(float)
    out["PAID_ALOJA"] = paid_aloja
    out["IS_MARKET_LODG"] = is_market
    out["LODG_DISAGREE"] = ((is_market == 0) == (paid_aloja == 1)).astype(float)
    out["SOLO_PAID_LODG"] = paid_aloja * (df["MIEMV"] == 1).to_numpy(float)
    out["PAID_LODG_NIGHTS"] = paid_aloja * n
    out["PAID_LODG_SQRTN"] = paid_aloja * np.sqrt(n)
    out["PAID_FOOD_DAYS"] = (df["GASTO_BAREST"] == "Sí").to_numpy(float) * days
    out["PAID_PAQ_NIGHTS"] = (df["GASTO_PAQ"] == "Sí").to_numpy(float) * n
    out["HIGH_INC_X_SQRTN"] = out["IS_HIGH_INC"] * np.sqrt(days)

    # Spending counts & activity counts
    out["N_GASTO"] = sum((df[c] == "Sí").astype(float) for c in GASTO_COLS)
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]
    out["N_ACTI"] = sum((df[c] == "Sí").astype(float) for c in acti_cols)
    viaja_cols = [c for c in df.columns if c.startswith("VIAJA_")]
    out["N_COMPANION_TYPES"] = sum((df[c] == "Sí").astype(float) for c in viaja_cols)

    # Stars numeric
    out["STARS_NUM"] = df["NESTR_PPAL"].map(STARS_MAP).fillna(0.0).to_numpy(float)
    out["STARS_X_NIGHTS"] = out["STARS_NUM"] * paid_aloja * n

    # Geography / special transport
    km = np.nan_to_num(dist_km(df), nan=0.0)
    out["DIST_KM_FILLED"] = km
    out["LOG_DIST_KM"] = np.log1p(km)
    out["IS_ABROAD"] = (df["PAISDEST"] != "España").astype(float)
    out["IS_OUTSIDE_EU"] = (~df["PAISDEST"].isin(["España", "Resto de Europa"])).astype(float)
    out["IS_ISLAND_DEST"] = df["PROVDEST"].isin(ISLAND_PROVS).astype(float)
    out["IS_CRUISE"] = (
        (df["TRANSPRIN"] == "Crucero") | (df["ALOJAPRIN"] == "Crucero")
    ).astype(float)
    out["IS_YACHT"] = df["TRANSPRIN"].fillna("").str.startswith("Embarcación náutica").astype(float)
    out["IS_FLIGHT"] = (df["TRANSPRIN"] == "Transporte aéreo").astype(float)
    out["LOG_NPERNOC"] = np.log1p(n)
    out["SQRT_NPERNOC"] = np.sqrt(n)
    out["OUTSIDE_EU_X_SQRTN"] = out["IS_OUTSIDE_EU"] * np.sqrt(days)
    out["OUTSIDE_EU_X_N"] = out["IS_OUTSIDE_EU"] * n
    return out


# ---------------------------------------------------------------------------
# Model A: 7-Component Structural Additive Ridge (fast, interpretable, smooth)
# ---------------------------------------------------------------------------

def _gasto_gates(df):
    """Return dict of binary gates for each of the 7 GASTO categories."""
    gates = {}
    for c in GASTO_COLS:
        gates[c] = (df[c] == "Sí").to_numpy(float)
    gates["GASTO_PAQ_NA"] = df["GASTO_PAQ"].isna().to_numpy(float)
    return gates


def _glm_cat_frames(df):
    """Build per-component categorical frames for the 7-component structural GLM."""
    cats = cost_offset.trip_categories(df)
    miem_cat = df["MIEMV"].clip(upper=5).astype(int).astype(str)
    ingr = df["INGR_HOG"].fillna("NA").astype(str)
    market = np.where(df["ALOJAPRIN"].isin(trees.NON_MARKET), "nonmarket", "market")
    pais = cats["PAISDEST"]
    aloja = cats["ALOJAPRIN"]
    trans = cats["TRANSPRIN"]
    stars = cats["NESTR_PPAL"]
    prov = cats["PROVDEST"]

    # 1. PAQ component features
    f_paq = pd.DataFrame({
        "PAISDEST": pais,
        "ALOJAPRIN": aloja,
        "TRANSPRIN": trans,
        "PAIS_ALOJA": pais + "|" + aloja,
        "PAIS_TRANS": pais + "|" + trans,
        "NESTR_PPAL": stars,
        "PAQ_TRANSP": cats["PAQ_TRANSP"],
        "PAQ_ALOJA": cats["PAQ_ALOJA"],
        "PAQ_COMBEB": cats["PAQ_COMBEB"],
        "PAQ_ACT": cats["PAQ_ACT"],
        "ANT_PAQ": cats["ANT_PAQ"],
        "RESERV_PAQ": cats["RESERV_PAQ"],
        "INGR_HOG": ingr,
        "MIEM_CAT": miem_cat,
    }, index=df.index)

    # 2. ALOJA component features
    f_aloja = pd.DataFrame({
        "PAISDEST": pais,
        "ALOJAPRIN": aloja,
        "PAIS_ALOJA": pais + "|" + aloja,
        "NESTR_PPAL": stars,
        "PAIS_STARS": pais + "|" + stars,
        "ALOJA_STARS": aloja + "|" + stars,
        "PROVDEST": prov,
        "CCAADEST": cats["CCAADEST"],
        "RESERV_ALOJA": cats["RESERV_ALOJA"],
        "ANT_ALOJA": cats["ANT_ALOJA"],
        "PAGO_ALOJA": cats["PAGO_ALOJA"],
        "INGR_HOG": ingr,
        "INGR_MKT": ingr + "|" + market,
        "MIEM_CAT": miem_cat,
        "ALOJA_MIEM": aloja + "|" + (df["MIEMV"] == 1).astype(str),
        "TIPOVIAJ": cats["TIPOVIAJ"],
        "MOTIV": cats["MOTIV"],
        "PAQUETE": cats["PAQUETE"],
    }, index=df.index)

    # 3. TRANS component features
    f_trans = pd.DataFrame({
        "PAISDEST": pais,
        "TRANSPRIN": trans,
        "PAIS_TRANS": pais + "|" + trans,
        "LOW_COST": cats["LOW_COST"],
        "AVE": cats["AVE"],
        "ANT_TRANSP": cats["ANT_TRANSP"],
        "RESERV_TRANSP": cats["RESERV_TRANSP"],
        "PAGO_TRANS": cats["PAGO_TRANS"],
        "route_booking": cats["route_booking"],
        "route_payer": cats["route_payer"],
        "BLOQUE_ETAPAS": cats["BLOQUE_ETAPAS"],
        "PROVDEST": prov,
        "CCAA_RES": cats["CCAA_RESIDENCIA"],
        "INGR_HOG": ingr,
        "MIEM_CAT": miem_cat,
        "PAQUETE": cats["PAQUETE"],
    }, index=df.index)

    # 4. BAREST component features
    f_barest = pd.DataFrame({
        "PAISDEST": pais,
        "ALOJAPRIN": aloja,
        "PAIS_MKT": pais + "|" + market,
        "INGR_HOG": ingr,
        "PAGO_MANUT": cats["PAGO_MANUT"],
        "PAQ_COMBEB": cats["PAQ_COMBEB"],
        "TIPOVIAJ": cats["TIPOVIAJ"],
        "MOTIV": cats["MOTIV"],
        "MIEM_CAT": miem_cat,
        "VIAJA_SOLO": cats["VIAJA_SOLO"],
    }, index=df.index)

    # 5. ACT component features
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]
    f_act = pd.DataFrame({
        "PAISDEST": pais,
        "INGR_HOG": ingr,
        "MOTIV": cats["MOTIV"],
        "TIPOVIAJ": cats["TIPOVIAJ"],
    }, index=df.index)
    for c in acti_cols:
        f_act[c] = cats[c]

    # 6. BIENDUR component features
    f_biendur = pd.DataFrame({
        "PAISDEST": pais,
        "INGR_HOG": ingr,
        "ACTI_COMPRAS": cats["ACTI_COMPRAS"],
    }, index=df.index)

    # 7. RESTO component features
    f_resto = pd.DataFrame({
        "PAISDEST": pais,
        "ALOJAPRIN": aloja,
        "TRANSPRIN": trans,
        "INGR_HOG": ingr,
        "MIEM_CAT": miem_cat,
    }, index=df.index)

    return {
        "GASTO_PAQ": f_paq,
        "GASTO_ALOJA": f_aloja,
        "GASTO_TRANS": f_trans,
        "GASTO_BAREST": f_barest,
        "GASTO_ACT": f_act,
        "GASTO_BIENDUR": f_biendur,
        "GASTO_RESTO": f_resto,
    }


def _build_7comp_matrix(df, encoders=None):
    """Build block-structured sparse design matrix gated by the 7 GASTO_* flags."""
    frames = _glm_cat_frames(df)
    gates = _gasto_gates(df)
    n = df["NPERNOC"].to_numpy(float)
    days = n + 1.0
    km = np.nan_to_num(dist_km(df), nan=0.0) / 500.0
    log_km = np.log1p(np.nan_to_num(dist_km(df), nan=0.0) / 250.0)
    n_acti = sum((df[c] == "Sí").to_numpy(float) for c in df.columns if c.startswith("ACTI_")) / 5.0

    # Reference duration scalings per component (keeps Ridge penalty balanced)
    n_s = np.sqrt(n / 5.0)[:, None]
    n_lin = (n / 10.0)[:, None]
    d_s = np.sqrt(days / 6.0)[:, None]
    d_lin = (days / 10.0)[:, None]
    n_log = np.log1p(n / 5.0)[:, None]

    fit_mode = encoders is None
    if fit_mode:
        encoders = {}

    blocks = []
    block_slices = {}
    col_ptr = 0

    def add_block(name, mats):
        nonlocal col_ptr
        blk = hstack(mats, format="csr")
        blocks.append(blk)
        block_slices[name] = (col_ptr, col_ptr + blk.shape[1])
        col_ptr += blk.shape[1]

    # 1. PAQ: fixed + sqrt(n) + linear(n)
    g_paq = gates["GASTO_PAQ"][:, None]
    if fit_mode:
        encoders["GASTO_PAQ"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_PAQ"])
    M_paq = encoders["GASTO_PAQ"].transform(frames["GASTO_PAQ"])
    add_block("GASTO_PAQ", [
        M_paq.multiply(g_paq),
        M_paq.multiply(g_paq * n_s),
        M_paq.multiply(g_paq * n_lin),
        csr_matrix(g_paq),
        csr_matrix(g_paq * n_s),
        csr_matrix(g_paq * n_lin),
        csr_matrix(gates["GASTO_PAQ_NA"][:, None]),
        csr_matrix(gates["GASTO_PAQ_NA"][:, None] * n_s),
    ])

    # 2. ALOJA: fixed + sqrt(n) + linear(n) + log(n)
    g_aloja = gates["GASTO_ALOJA"][:, None]
    if fit_mode:
        encoders["GASTO_ALOJA"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_ALOJA"])
    M_aloja = encoders["GASTO_ALOJA"].transform(frames["GASTO_ALOJA"])
    add_block("GASTO_ALOJA", [
        M_aloja.multiply(g_aloja),
        M_aloja.multiply(g_aloja * n_s),
        M_aloja.multiply(g_aloja * n_lin),
        csr_matrix(g_aloja),
        csr_matrix(g_aloja * n_s),
        csr_matrix(g_aloja * n_lin),
        csr_matrix(g_aloja * n_log),
    ])

    # 3. TRANS: fixed + log(n) + distance x transport
    g_trans = gates["GASTO_TRANS"][:, None]
    if fit_mode:
        encoders["GASTO_TRANS"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_TRANS"])
        encoders["TRANS_SHORT"] = OneHotEncoder(handle_unknown="ignore").fit(frames["GASTO_TRANS"][["PAISDEST", "TRANSPRIN"]])
    M_trans = encoders["GASTO_TRANS"].transform(frames["GASTO_TRANS"])
    M_tr_s = encoders["TRANS_SHORT"].transform(frames["GASTO_TRANS"][["PAISDEST", "TRANSPRIN"]])
    add_block("GASTO_TRANS", [
        M_trans.multiply(g_trans),
        M_tr_s.multiply(g_trans * n_log),
        M_tr_s.multiply(g_trans * km[:, None]),
        M_tr_s.multiply(g_trans * log_km[:, None]),
        csr_matrix(g_trans),
        csr_matrix(g_trans * km[:, None]),
        csr_matrix(g_trans * log_km[:, None]),
    ])

    # 4. BAREST: fixed + sqrt(days) + linear(days)
    g_bar = gates["GASTO_BAREST"][:, None]
    if fit_mode:
        encoders["GASTO_BAREST"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_BAREST"])
    M_bar = encoders["GASTO_BAREST"].transform(frames["GASTO_BAREST"])
    add_block("GASTO_BAREST", [
        M_bar.multiply(g_bar),
        M_bar.multiply(g_bar * d_s),
        M_bar.multiply(g_bar * d_lin),
        csr_matrix(g_bar),
        csr_matrix(g_bar * d_s),
        csr_matrix(g_bar * d_lin),
    ])

    # 5. ACT: fixed + sqrt(days) + n_acti
    g_act = gates["GASTO_ACT"][:, None]
    if fit_mode:
        encoders["GASTO_ACT"] = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(frames["GASTO_ACT"])
    M_act = encoders["GASTO_ACT"].transform(frames["GASTO_ACT"])
    add_block("GASTO_ACT", [
        M_act.multiply(g_act),
        M_act.multiply(g_act * d_s),
        csr_matrix(g_act),
        csr_matrix(g_act * n_acti[:, None]),
        csr_matrix(g_act * d_s),
    ])

    # 6. BIENDUR: fixed + sqrt(days)
    g_bd = gates["GASTO_BIENDUR"][:, None]
    if fit_mode:
        encoders["GASTO_BIENDUR"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_BIENDUR"])
    M_bd = encoders["GASTO_BIENDUR"].transform(frames["GASTO_BIENDUR"])
    add_block("GASTO_BIENDUR", [
        M_bd.multiply(g_bd),
        csr_matrix(g_bd),
        csr_matrix(g_bd * d_s),
    ])

    # 7. RESTO: fixed + sqrt(days) + linear(days)
    g_res = gates["GASTO_RESTO"][:, None]
    if fit_mode:
        encoders["GASTO_RESTO"] = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(frames["GASTO_RESTO"])
    M_res = encoders["GASTO_RESTO"].transform(frames["GASTO_RESTO"])
    add_block("GASTO_RESTO", [
        M_res.multiply(g_res),
        M_res.multiply(g_res * d_s),
        csr_matrix(g_res),
        csr_matrix(g_res * d_s),
        csr_matrix(g_res * d_lin),
        csr_matrix(g_res * km[:, None]),
    ])

    X_mat = hstack(blocks, format="csr")
    return X_mat, encoders, block_slices


def fit_predict_glm_7comp(X_tr, y_tr, X_va, alpha=15.0, return_components=False):
    """Fit 7-component structural additive Ridge on raw euros.

    When return_components=True, returns (pred_total, comp_dict) where comp_dict
    maps each GASTO_* name to its estimated euro contribution.
    """
    M_tr, encoders, slices = _build_7comp_matrix(X_tr)
    M_va, _, _ = _build_7comp_matrix(X_va, encoders=encoders)
    model = Ridge(alpha=alpha, fit_intercept=False, solver="lsqr", tol=1e-7)
    model.fit(M_tr, y_tr)
    pred = np.maximum(model.predict(M_va), 0.0)
    if not return_components:
        return pred
    coef = model.coef_
    comps = {}
    for name, (s, e) in slices.items():
        comps[name] = np.asarray(M_va[:, s:e].dot(coef[s:e])).ravel()
    return pred, comps


def oof_glm_7comp(X_tr, y_tr, X_va, alpha=15.0):
    """Strictly group-OOF 7-component estimates for X_tr + full-fit estimates for X_va."""
    oof_total = np.empty(len(X_tr), dtype=float)
    oof_comps = {c: np.empty(len(X_tr), dtype=float) for c in GASTO_COLS}
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        p_va, c_va = fit_predict_glm_7comp(
            X_tr.iloc[itr], y_tr[itr], X_tr.iloc[iva], alpha=alpha, return_components=True
        )
        oof_total[iva] = p_va
        for c in GASTO_COLS:
            oof_comps[c][iva] = c_va[c]
    va_total, va_comps = fit_predict_glm_7comp(X_tr, y_tr, X_va, alpha=alpha, return_components=True)
    return oof_total, oof_comps, va_total, va_comps


# ---------------------------------------------------------------------------
def eval_20f(name, fn, save_cache=True):
    """Evaluate a fit_predict function across all 20 grouped dev folds (r=0,1,2,100)."""
    X, y, groups, is_lock = prepare._split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]
    cache_dir = Path(__file__).resolve().parent / "cache" / "lab"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_scores = []
    rep_means = {}
    oofs = {}
    for r in [0, 1, 2, 100]:
        oof = np.empty(len(yd), dtype=float)
        r_scores = []
        for tr, va in prepare._folds(gd, r):
            p = prepare._check(fn(Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
            oof[va] = p
            r_scores.append(prepare.rmse(yd[va], p))
        rep_means[r] = float(np.mean(r_scores))
        all_scores.extend(r_scores)
        oofs[r] = oof
        if save_cache:
            np.save(cache_dir / f"{name}_r{r}.npy", oof)

    s15 = np.array(all_scores[:15])
    s20 = np.array(all_scores)
    # 71 long trips outside Europe (pooled across repeats)
    long_m = (~Xd["PAISDEST"].isin(["España", "Resto de Europa"])) & (Xd["NPERNOC"] >= 14)
    long_rmse = float(np.sqrt(np.mean([(yd[long_m] - oofs[r][long_m]) ** 2 for r in [0, 1, 2, 100]])))
    print(
        f"{name:26s} | 20f={s20.mean():.2f}±{s20.std(ddof=1):.2f} | "
        f"15f={s15.mean():.2f} | r100={rep_means[100]:.2f} | "
        f"long71={long_rmse:.2f} | ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return s20.mean(), oofs


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("glm", "both"):
        for a in [10.0, 20.0, 40.0]:
            eval_20f(f"struct_7comp_glm_a{int(a)}", lambda Xtr, ytr, Xva, a=a: fit_predict_glm_7comp(Xtr, ytr, Xva, alpha=a), save_cache=(a == 20.0))
