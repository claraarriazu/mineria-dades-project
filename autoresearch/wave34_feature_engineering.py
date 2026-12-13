"""Wave 34: Fundamental Feature Engineering (5 Orthogonal Domain & External-Data Blocks).

Every block is strictly leak-free (all fitted transforms fit inside CV folds) and Rule 7 / 13
compliant (public INE Table 2059 August 2025 provincial Hotel ADR hardcoded for offline
reproducibility):
  - Block 1 (`ine_prov_adr_features`): Official INE Table 2059 August 2025 Hotel ADR (EUR/night)
    for all 52 Spanish provinces (211.23 EUR Balears -> 59.07 EUR Ciudad Real, 3.6x spread!)
    + physically grounded euro lodging budgets (`EST_ADR_LODG_COST`, `EST_ADR_PER_TRAVELER`,
    `EST_ADR_X_STARS`).
  - Block 2 (`gasto_basket_features`): Exact 7-flag `GASTO_*` basket fingerprint + cost-shifting
    mismatch flags (`MARKET_LODG_NO_GASTO_ALOJA`, `AIR_NO_GASTO_TRANS`, `N_NON_ESSENTIAL_GASTO`).
  - Block 3 (`booking_channel_features`): `ANT_PAQ_LOGDAYS` (926 -> 1956 EUR monotonic gradient!),
    `ANT_ALL_MAX_LOGDAYS`, `ANT_GAP_ALOJA_TRANS`, `N_BOOKED_AGENCY`, `N_BOOKED_WEB`,
    `IS_DIRECT_INPERSON_TRANS` (407 EUR vs 849 web vs 1151 agency).
  - Block 4 (`acti_svd_features`): 5-component TruncatedSVD over all 26 sparse `ACTI_*` columns
    (fit strictly on `X_tr`) -> dense continuous trip-lifestyle archetypes for shallow trees.
  - Block 5 (`party_economics_features`): Per-person & shared-lodging party economics (`MIEMV`,
    `VIAJA_*`, `INGR_MID`).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import TruncatedSVD
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import survey_ordinals
import trees
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19
import wave22_cat_d5_revolution as w22
import wave27_pruned_and_cleaned as w27

# Official public INE Table 2059: Tarifa Media Diaria (ADR, EUR/night), August 2025 (2025M08).
# Source: https://www.ine.es/jaxiT3/Datos.htm?t=2059 (Coyuntura Turística Hotelera, public open data).
INE_ADR_2025M08 = {
    "Balears (Illes)": 211.23,
    "Málaga": 203.87,
    "Guipúzcoa": 202.42,
    "Cádiz": 187.74,
    "Huelva": 168.99,
    "Almería": 163.02,
    "Alicante/Alacant": 159.09,
    "Castellón/Castelló": 152.88,
    "Palmas (Las)": 151.44,
    "Tarragona": 150.47,
    "Barcelona": 148.23,
    "Girona": 147.79,
    "Santa Cruz de Tenerife": 143.52,
    "Cantabria": 136.50,
    "Vizcaya": 133.72,
    "Madrid": 122.56,
    "Asturias": 121.20,
    "Valencia/València": 116.68,
    "Pontevedra": 107.89,
    "Álava": 102.40,
    "Murcia": 101.72,
    "Granada": 98.84,
    "Huesca": 95.77,
    "Coruña (A)": 95.25,
    "Melilla": 89.76,
    "Segovia": 89.07,
    "Lleida": 87.53,
    "Ceuta": 86.96,
    "Guadalajara": 86.49,
    "Teruel": 86.33,
    "Rioja (La)": 85.30,
    "Navarra": 84.18,
    "Sevilla": 83.00,
    "Burgos": 82.66,
    "Valladolid": 81.30,
    "Lugo": 79.84,
    "Soria": 79.53,
    "Cuenca": 76.59,
    "Cáceres": 76.25,
    "Toledo": 74.19,
    "Zamora": 74.01,
    "Albacete": 73.27,
    "Salamanca": 72.79,
    "Ourense": 72.33,
    "Zaragoza": 72.03,
    "Jaén": 71.77,
    "Ávila": 71.06,
    "León": 70.76,
    "Badajoz": 69.32,
    "Palencia": 66.55,
    "Córdoba": 65.42,
    "Ciudad Real": 59.07,
}

ANT_DAYS_MAP = {
    "En el mismo día": 0.5,
    "de 2 a 7 días": 4.0,
    "de 8 a 15 días": 11.0,
    "de 16 a 30 días": 23.0,
    "de 31 a 90 días": 55.0,
    "Más de 3 meses": 120.0,
}


def ine_prov_adr_features(df):
    """Block 1: Official INE August 2025 Provincial Hotel ADR + physically grounded lodging budgets."""
    adr = df["PROVDEST"].map(INE_ADR_2025M08).to_numpy(dtype=float)
    adr_fill = np.where(np.isfinite(adr), adr, 155.7)  # 155.7 = official INE national Aug 2025 ADR
    dom = s7.domain_features(df)
    paid_n = dom["PAID_LODG_NIGHTS"].to_numpy(dtype=float)
    stars = dom["STARS_NUM"].fillna(3.0).to_numpy(dtype=float)
    miemv = np.maximum(df["MIEMV"].fillna(1.0).to_numpy(dtype=float), 1.0)
    geo = w15.geo_and_activity_features(df)
    orig_gdp = np.maximum(geo["ORIGIN_GDP_PC"].to_numpy(dtype=float), 1.0)

    est_lodg = adr_fill * paid_n
    return pd.DataFrame({
        "PROVDEST_ADR": adr,
        "EST_ADR_LODG_COST": est_lodg,
        "EST_ADR_PER_TRAVELER": est_lodg / miemv,
        "EST_ADR_X_STARS": adr_fill * (0.55 + 0.18 * stars) * paid_n,
        "DEST_ADR_VS_ORIG_GDP": adr_fill / orig_gdp,
    }, index=df.index)


def gasto_basket_features(df):
    """Block 2: Exact 7-flag GASTO_* spending-basket fingerprint + cost-shifting flags."""
    gcols = ["GASTO_PAQ", "GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST", "GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO"]
    pat = df[gcols].apply(lambda r: "".join("1" if v == "Sí" else "0" for v in r), axis=1)
    is_mkt = (~df["ALOJAPRIN"].isin(trees.NON_MARKET)).to_numpy(float)
    no_g_aloja = (df["GASTO_ALOJA"] != "Sí").to_numpy(float)
    is_air = (df["TRANSPRIN"] == "Transporte aéreo").to_numpy(float)
    no_g_trans = (df["GASTO_TRANS"] != "Sí").to_numpy(float)
    n_discr = sum((df[c] == "Sí").astype(float) for c in ["GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO"])
    return pd.DataFrame({
        "GASTO_PATTERN": pat.astype(str),
        "MARKET_LODG_NO_GASTO_ALOJA": is_mkt * no_g_aloja,
        "AIR_NO_GASTO_TRANS": is_air * no_g_trans,
        "N_NON_ESSENTIAL_GASTO": n_discr.to_numpy(float),
    }, index=df.index)


def booking_channel_features(df):
    """Block 3: ANT_PAQ lead time, lead-time gaps, and booking-channel sophistication."""
    o = survey_ordinals.ordinal_features(df)
    ant_a = o["ANT_ALOJA_LOGDAYS"].to_numpy(float)
    ant_t = o["ANT_TRANSP_LOGDAYS"].to_numpy(float)
    ant_p = np.log1p(df["ANT_PAQ"].map(ANT_DAYS_MAP).fillna(0.0).to_numpy(float))
    ant_all_max = np.maximum(np.maximum(ant_a, ant_t), ant_p)

    r_cols = ["RESERV_ALOJA", "RESERV_TRANSP", "RESERV_PAQ"]
    n_agency = sum(df[c].fillna("").astype(str).str.lower().str.contains("agencia").astype(float) for c in r_cols)
    n_web = sum(df[c].fillna("").astype(str).str.lower().str.contains("web").astype(float) for c in r_cols)
    is_inperson_tr = df["RESERV_TRANSP"].fillna("").astype(str).str.lower().str.contains("presencial").astype(float)

    return pd.DataFrame({
        "ANT_PAQ_LOGDAYS": ant_p,
        "ANT_ALL_MAX_LOGDAYS": ant_all_max,
        "ANT_GAP_ALOJA_TRANS": ant_a - ant_t,
        "N_BOOKED_AGENCY": n_agency.to_numpy(float),
        "N_BOOKED_WEB": n_web.to_numpy(float),
        "IS_DIRECT_INPERSON_TRANS": is_inperson_tr.to_numpy(float),
    }, index=df.index)


def acti_svd_features(X_tr, X_va, n_components=5):
    """Block 4: 5-component TruncatedSVD on all 26 ACTI_* flags (fit strictly on X_tr)."""
    acti_cols = [c for c in X_tr.columns if c.startswith("ACTI_")]
    A_tr = np.column_stack([(X_tr[c] == "Sí").to_numpy(dtype=float) for c in acti_cols])
    A_va = np.column_stack([(X_va[c] == "Sí").to_numpy(dtype=float) for c in acti_cols])
    svd = TruncatedSVD(n_components=n_components, random_state=trees.RS)
    Z_tr = svd.fit_transform(A_tr)
    Z_va = svd.transform(A_va)
    cols = [f"ACTI_SVD_{i}" for i in range(n_components)]
    return pd.DataFrame(Z_tr, index=X_tr.index, columns=cols), pd.DataFrame(Z_va, index=X_va.index, columns=cols)


def party_economics_features(df):
    """Block 5: Per-person & shared-lodging party economics."""
    dom = s7.domain_features(df)
    paid_n = dom["PAID_LODG_NIGHTS"].to_numpy(float)
    ingr = dom["INGR_MID"].fillna(dom["INGR_MID"].median()).to_numpy(float)
    miemv = np.maximum(df["MIEMV"].fillna(1.0).to_numpy(float), 1.0)
    v_cols = ["VIAJA_PAREJA", "VIAJA_HIJOS", "VIAJA_OTROSFAMILIARES", "VIAJA_AMIGOS", "VIAJA_COMPTRABAJO"]
    n_co = sum((df[c] == "Sí").astype(float) for c in v_cols)
    return pd.DataFrame({
        "PAID_NIGHTS_PER_MIEMV": paid_n / miemv,
        "PAID_NIGHTS_PER_SQRT_MIEMV": paid_n / np.sqrt(miemv),
        "INGR_PER_TRAVELER": ingr / miemv,
        "N_CO_TRAVELERS_TYPES": n_co.to_numpy(float),
    }, index=df.index)


def add_fe_blocks(tr, va, X_tr, X_va, blocks=("adr", "gasto", "booking", "acti", "party"), for_cat=False):
    """Attach selected Wave 34 feature blocks cleanly without leakage."""
    if "adr" in blocks:
        d1, d2 = ine_prov_adr_features(X_tr), ine_prov_adr_features(X_va)
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    if "gasto" in blocks:
        d1, d2 = gasto_basket_features(X_tr), gasto_basket_features(X_va)
        for c in d1.columns:
            if c == "GASTO_PATTERN":
                if for_cat:
                    tr[c], va[c] = d1[c].astype(str).to_numpy(), d2[c].astype(str).to_numpy()
                else:
                    tr[c] = d1[c].astype("category")
                    va[c] = pd.Categorical(d2[c], categories=tr[c].cat.categories)
            else:
                tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    if "booking" in blocks:
        d1, d2 = booking_channel_features(X_tr), booking_channel_features(X_va)
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    if "acti" in blocks:
        d1, d2 = acti_svd_features(X_tr, X_va)
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    if "party" in blocks:
        d1, d2 = party_economics_features(X_tr), party_economics_features(X_va)
        for c in d1.columns:
            tr[c], va[c] = d1[c].to_numpy(), d2[c].to_numpy()
    return tr, va


def _fit_lgb_fe(X_tr, y_tr, X_va, blocks, tw_p=1.8, seed_base=26100):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=True)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = add_fe_blocks(tr, va, X_tr, X_va, blocks=blocks, for_cat=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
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


def _fit_cat_fe(X_tr, y_tr, X_va, blocks, tw_p=1.6, depth=4, iters=3400, seed_base=26600):
    tr_c, va_c, cat_cols = w22._prep_cat_frames(X_tr, y_tr, X_va, with_v3=True, with_hte=True)
    tr_c, va_c = add_fe_blocks(tr_c, va_c, X_tr, X_va, blocks=blocks, for_cat=True)
    cat_cols = list(cat_cols) + (["GASTO_PATTERN"] if "gasto" in blocks else [])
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


def _fit_xgb_fe_gpu(X_tr, y_tr, X_va, blocks, tw_p=1.6, with_hte=False, seed_base=26800):
    tr, va = w17.prep_geo_v3(X_tr, y_tr, X_va, with_hte=with_hte)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    for c in r_tr.columns:
        tr[c], va[c] = r_tr[c].to_numpy(), r_va[c].to_numpy()
    tr, va = add_fe_blocks(tr, va, X_tr, X_va, blocks=blocks, for_cat=False)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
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


REGISTRY = {
    # Fast LGBM ablations (~2.5 min each) vs lgb_d4_v3_tw18 baseline (159.09)
    "lgb_fe_adr":     lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("adr",), 1.8, 26100),
    "lgb_fe_gasto":   lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("gasto",), 1.8, 26110),
    "lgb_fe_booking": lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("booking",), 1.8, 26120),
    "lgb_fe_acti":    lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("acti",), 1.8, 26130),
    "lgb_fe_party":   lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("party",), 1.8, 26140),
    "lgb_fe_all5":    lambda Xtr, ytr, Xva: _fit_lgb_fe(Xtr, ytr, Xva, ("adr", "gasto", "booking", "acti", "party"), 1.8, 26150),
    # Full-power CatBoost & GPU XGBoost models on the new FE blocks
    "cat_d4_fe_all5_tw16": lambda Xtr, ytr, Xva: _fit_cat_fe(Xtr, ytr, Xva, ("adr", "gasto", "booking", "acti", "party"), 1.6, 4, 3400, 26600),
    "cat_d3_fe_all5_tw17": lambda Xtr, ytr, Xva: _fit_cat_fe(Xtr, ytr, Xva, ("adr", "gasto", "booking", "acti", "party"), 1.7, 3, 4500, 26700),
    "xgb_fe_all5_tw16_gpu": lambda Xtr, ytr, Xva: _fit_xgb_fe_gpu(Xtr, ytr, Xva, ("adr", "gasto", "booking", "acti", "party"), 1.6, False, 26800),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
