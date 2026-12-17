"""Estimate trip costs and encode categories from training trips only."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor, Ridge, TweedieRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import NON_MARKET_LODGING

from src.preprocessing.data_prep import COMMUTE, ORDINAL_MAPS, clean_frame
from src.preprocessing.external_ine import (
    CCAA_GDP_PC,
    INE_NATIONAL_ADR_AUG25,
    INE_PROV_ADR_AUG25,
    INE_STAR_ADR_AUG25,
    INE_STAR_ADR_MULT,
)
from src.preprocessing.geo import (
    CCAA_CODE_TO_NAME,
    COASTAL_PROVS,
    dist_km,
    non_peninsular_crossing,
)
from src.evaluation.validation import grouped_folds, make_groups

HIGH_SPEND_ACTI = [
    "ACTI_RELAX", "ACTI_NAVEGA", "ACTI_VISITASCULTU", "ACTI_CIUDADES",
    "ACTI_TEMATICOS", "ACTI_COMPRAS", "ACTI_ESPECDEPOR", "ACTI_GOLF",
    "ACTI_GASTRO", "ACTI_ESPECULTU",
]

GASTO_COLS = [
    "GASTO_PAQ", "GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST",
    "GASTO_ACT", "GASTO_BIENDUR", "GASTO_RESTO",
]

INGR_EUR_MAP = {
    "Hasta 999 euros": 750.0,
    "De 1000 a 1499 euros": 1250.0,
    "De 1500 a 2499 euros": 2000.0,
    "De 2500 a 3499 euros": 3000.0,
    "De 3500 a 4999 euros": 4250.0,
    "5000 euros o más": 6500.0,
}

ANT_DAYS_MAP = {
    "En el mismo día": 0.5,
    "de 2 a 7 días": 4.5,
    "de 8 a 15 días": 11.5,
    "de 16 a 30 días": 23.0,
    "de 31 a 90 días": 60.0,
    "Más de 3 meses": 120.0,
}


def duration_scale(df: pd.DataFrame, mode: str = "sqrt") -> np.ndarray:
    """Duration scaling factor s(X) used to stabilize variance across trip lengths."""
    n = df["NPERNOC"].to_numpy(dtype=float)
    if mode == "sqrt":
        return (n + 5.0) ** 0.5
    if mode == "pow25":
        return (n + 3.0) ** 0.25
    if mode == "concave_capped":
        return (np.minimum(n, 60.0) + 5.0) ** 0.5 + 0.15 * np.maximum(n - 60.0, 0.0) ** 0.5
    if mode == "adaptive":
        paid_lodg = (df["GASTO_ALOJA"].eq("Sí") | df["PAQ_ALOJA"].eq("Sí")).to_numpy()
        power = np.where(paid_lodg, 0.62, 0.35)
        return (n + 5.0) ** power
    raise ValueError(f"Unknown duration scale mode: {mode}")


def lodging_regime_v3(df: pd.DataFrame) -> pd.Series:
    """Economically ordered lodging/payment regime (cruises/yachts separated; retains base when employer pays)."""
    trans = df["TRANSPRIN"].astype(str)
    aloja = df["ALOJAPRIN"].astype(str)
    is_luxury_vessel = (trans == "Crucero") | (aloja == "Crucero") | trans.str.startswith("Embarcación")
    market = np.where(df["ALOJAPRIN"].isin(NON_MARKET_LODGING), "nonmarket", "market")
    base = (
        pd.Series(market, index=df.index)
        + "|"
        + df["GASTO_ALOJA"].fillna("NA").astype(str)
        + "|"
        + df["PAQ_ALOJA"].fillna("NA").astype(str)
    )
    return pd.Series(np.where(is_luxury_vessel, "luxury_vessel", base), index=df.index)


def booking_channel_v3(df: pd.DataFrame) -> pd.Series:
    """Clean booking channel classification from RESERV_TRANSP (no 'web o App' mislabeling)."""
    ch = df["RESERV_TRANSP"].fillna("").astype(str)
    agency = ch.str.startswith("En una agencia de viajes")
    direct = ch.str.startswith("Directamente")
    online = ch.str.contains("web", regex=False)
    other_web = ch.str.startswith("A través de web")
    no_sabe = ch == "No sabe"
    return pd.Series(
        np.select(
            [agency & online, agency, direct & online, direct, other_web, no_sabe],
            ["agency_online", "agency_offline", "direct_online", "direct_offline", "other_online", "no_sabe"],
            default="no_aplicable",
        ),
        index=df.index,
    )


def _ingr_equiv_log_and_flag(df: pd.DataFrame, med_fill: float = 7.2) -> tuple[np.ndarray, np.ndarray]:
    """OECD-equivalized log household income using MH (never MIEMV), plus refusal indicator."""
    ingr_eur = df["INGR_HOG"].map(INGR_EUR_MAP).to_numpy(float)
    no_cont = (df["INGR_HOG"].astype(str) == "No contesta").astype(float).to_numpy()
    mh = np.maximum(pd.to_numeric(df["MH"], errors="coerce").fillna(df["MIEMV"]).to_numpy(float), 1.0)
    equiv = 1.0 + 0.5 * np.maximum(mh - 1.0, 0.0)
    val = np.log(np.maximum(ingr_eur / equiv, 1.0))
    return np.where(np.isfinite(val), val, med_fill), no_cont


def _acti_clean_and_state(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """Activity block state and clean total across all 26 ACTI_* columns (0 when missing for GLMs)."""
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]
    commute = (df["TIPOVIAJ"].astype(str) == COMMUTE).to_numpy()
    all_no_inf = np.ones(len(df), dtype=bool)
    n_si = np.zeros(len(df), dtype=float)
    for c in acti_cols:
        s = df[c].astype(str)
        n_si += (s == "Sí").to_numpy(float)
        all_no_inf &= (s == "No informado").to_numpy()
    no_inf = (~commute) & all_no_inf
    state = pd.Series(
        np.where(commute, "no_aplicable", np.where(no_inf, "no_informado", "answered")),
        index=df.index,
    )
    n_acti = np.where(commute | no_inf, 0.0, n_si)
    return state, n_acti


def activity_polarity_features(df_raw: pd.DataFrame, apply_clean: bool = True, native_na_applicable: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    """Activity count, high-spend polarity count, and VFR family indicator (NaN when unreported)."""
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]
    commute = (df["TIPOVIAJ"].astype(str) == COMMUTE).to_numpy()
    all_no_inf = np.ones(len(df), dtype=bool)
    n_si = np.zeros(len(df), dtype=float)
    for c in acti_cols:
        s = df[c].astype(str)
        n_si += (s == "Sí").to_numpy(float)
        all_no_inf &= (s == "No informado").to_numpy()
    no_inf = (~commute) & all_no_inf
    state = pd.Series(
        np.where(commute, "no_aplicable", np.where(no_inf, "no_informado", "answered")),
        index=df.index,
    )
    present_hs = [c for c in HIGH_SPEND_ACTI if c in df.columns]
    n_hs = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in present_hs)
    is_fam = (df["ACTI_FAMILIA"].astype(str) == "Sí").to_numpy(float) if "ACTI_FAMILIA" in df.columns else np.zeros(len(df))

    n_acti_clean = np.where(commute, 0.0, np.where(no_inf, np.nan, n_si))
    hs_clean = np.where(commute, 0.0, np.where(no_inf, np.nan, n_hs))
    fam_clean = np.where(commute, 0.0, np.where(no_inf, np.nan, is_fam))
    ratio_clean = np.where(np.isfinite(hs_clean), hs_clean / np.maximum(n_acti_clean, 1.0), np.nan)
    feats = pd.DataFrame({
        "ACTI_BLOCK_STATE": state,
        "N_ACTI_CLEAN": n_acti_clean,
        "N_HIGH_SPEND_ACTI": hs_clean,
        "IS_FAMILIA_ACTI": fam_clean,
        "ACTI_SPEND_RATIO": ratio_clean,
    }, index=df_raw.index)
    return state, feats


def abroad_luxury_domain_features(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    """Clean, zero-snooping international, corporate (incl. commute), luxury, diaspora, and party-fraction features."""
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    pais = df["PAISDEST"].astype(str)
    is_ab = (pais != "España").to_numpy(float)
    out_eu = (~pais.isin(["España", "Resto de Europa"])).to_numpy(float)
    f_born = (df["PAISNAC"].astype(str) != "España").to_numpy(float)
    f_nat = (df["PAISNACIO"].astype(str) != "España").to_numpy(float) if "PAISNACIO" in df.columns else f_born
    emp = sum(
        df[c].astype(str).str.contains("Empresa").to_numpy(float)
        for c in ("PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT")
    )
    work = df["TIPOVIAJ"].astype(str).isin(["Trabajo", COMMUTE]).to_numpy(float)
    cong = (df["ACTI_CONGRESOS"].astype(str) == "Sí").to_numpy(float) if "ACTI_CONGRESOS" in df.columns else np.zeros(len(df))
    ag_tr = df["RESERV_TRANSP"].astype(str).str.lower().str.contains("agencia").to_numpy(float)
    noproc = ((df["ANT_ALOJA"].astype(str) == "No procede") | (df["ANT_TRANSP"].astype(str) == "No procede")).to_numpy(float)
    is_cr = ((df["TRANSPRIN"].astype(str) == "Crucero") | (df["ALOJAPRIN"].astype(str) == "Crucero")).to_numpy(float)
    is_ya = df["TRANSPRIN"].astype(str).str.startswith("Embarcación").to_numpy(float)
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    mh_raw = pd.to_numeric(df["MH"], errors="coerce").to_numpy(float)
    mh = np.maximum(np.where(np.isfinite(mh_raw), mh_raw, miem), 1.0)
    n = pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float)
    return pd.DataFrame({
        "ABROAD_BIZ_SCORE": is_ab * (emp + work + cong + ag_tr + noproc),
        "IS_RESTO_MUNDO_LONG": ((pais == "Resto del mundo").to_numpy() & (n >= 10.0)).astype(float),
        "OUT_EU_PAQ": out_eu * (df["PAQUETE"].astype(str) == "Sí").to_numpy(float),
        "OUT_EU_HIGH_INGR": out_eu * (df["INGR_HOG"].astype(str) == "5000 euros o más").to_numpy(float),
        "ABROAD_VIVSEC": is_ab * (df["VIVSEC"].astype(str) == "Sí").to_numpy(float),
        "IS_LUXURY_TRANS": np.maximum(is_cr, is_ya),
        "HOTEL_5STAR_ABROAD": is_ab * (df["NESTR_PPAL"].astype(str) == "5 estrellas").to_numpy(float),
        "FOREIGN_NAT_OUT_EU": out_eu * f_nat,
        "NATURALIZED_ABROAD": is_ab * f_born * (1.0 - f_nat),
        "TRAVEL_PARTY_FRAC": np.clip(miem / mh, 0.0, 1.0),
    }, index=df_raw.index)


def v25_physics_features(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    """High-t economic travel-spending physics features & official INE Aug 2025 ADR lookups (Rule 7)."""
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    pais = df["PAISDEST"].astype(str)
    is_dom = (pais == "España").to_numpy()
    is_ab = (~is_dom).astype(float)
    out_eu = (~pais.isin(["España", "Resto de Europa"])).to_numpy()

    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sqrt_n = (n + 5.0) ** 0.5

    aloja = df["ALOJAPRIN"].astype(str)
    trans = df["TRANSPRIN"].astype(str)
    is_nonmkt = df["ALOJAPRIN"].isin(NON_MARKET_LODGING).to_numpy()
    is_hotel = (aloja == "Hotel o apartahotel").to_numpy()
    is_paq = (df["PAQUETE"].astype(str) == "Sí").to_numpy()
    gasto_al = (df["GASTO_ALOJA"].astype(str) == "Sí").to_numpy()
    paid_lodg = gasto_al | (df["PAQ_ALOJA"].astype(str) == "Sí").to_numpy()
    paid_nights = np.where((~is_nonmkt) & paid_lodg, n, 0.0)

    stars_ord = df["NESTR_PPAL"].map(ORDINAL_MAPS["NESTR_PPAL"]).to_numpy(float)
    stars_5 = (df["NESTR_PPAL"].astype(str) == "5 estrellas").to_numpy(float)
    multi_stage = (df["BLOQUE_ETAPAS"].astype(str) == "Sí").to_numpy()

    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    miem15 = np.maximum(pd.to_numeric(df["MIEMV_15MAS"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    miem_kids = np.maximum(pd.to_numeric(df["MIEMV_15MENOS"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    whole_rental = aloja.str.startswith("Vivienda completa").to_numpy()

    # Room sharing physics: adults share ~2 per hotel room, whole apartment divided per adult earner
    room_share = np.where(is_hotel, np.ceil(miem15 / 2.0) / miem, 1.0 / miem)

    # Official INE Table 2059 (Aug 2025 Provincial ADR) & Table 2058 (Star tier multipliers)
    prov_adr = df["PROVDEST"].map(INE_PROV_ADR_AUG25).to_numpy(float)
    star_mult = pd.Series(stars_ord).map(INE_STAR_ADR_MULT).fillna(1.0).to_numpy(float)
    ine_prov_adr_log = np.where(is_dom & np.isfinite(prov_adr), np.log(np.maximum(prov_adr, 1.0) / INE_NATIONAL_ADR_AUG25), np.nan)
    ine_lodg_raw = np.where(is_dom & np.isfinite(prov_adr) & (paid_nights > 0.0), prov_adr * star_mult * paid_nights * room_share, 0.0)

    # Origin regional GDP/capita
    ccaa_num = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce").fillna(-1).astype(int)
    orig_gdp = ccaa_num.map(CCAA_GDP_PC).fillna(30.0).to_numpy(float)

    # 3-way NACION x Abroad decomposition (resolves 204 EUR dual-citizen vs foreign-only split on Out-EU)
    nacion = df["NACION"].astype(str) if "NACION" in df.columns else pd.Series("Sólo española", index=df.index)
    f_born = (df["PAISNAC"].astype(str) != "España").to_numpy(float)
    is_dual_nat = (nacion == "Española y extranjera").to_numpy(float)
    is_for_only = (nacion == "Sólo extranjera").to_numpy(float)
    is_esp_only = (nacion == "Sólo española").to_numpy(float)

    # Employer payer & durable goods & luxury vessels
    pago_al_emp = df["PAGO_ALOJA"].astype(str).str.contains("Empresa").to_numpy(float)
    emp_cnt = sum(df[c].astype(str).str.contains("Empresa").to_numpy(float) for c in ("PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT"))
    biendur = (df["GASTO_BIENDUR"].astype(str) == "Sí").to_numpy(float)
    is_lux_vess = ((trans == "Crucero") | (aloja == "Crucero") | trans.str.startswith("Embarcación")).astype(float).to_numpy()
    is_yacht = trans.str.startswith("Embarcación").to_numpy(float)

    # Package item breadth & package without lodging
    n_paq_items = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in ("PAQ_TRANSP", "PAQ_ALOJA", "PAQ_COMBEB", "PAQ_ACT"))
    paq_no_aloja = (is_paq & (df["PAQ_ALOJA"].astype(str) == "No")).astype(float)

    # First-time destination visit & employer-owner (fixed exact CSV phrasing: "emplea a otras personas")
    first_time = (df["FIDELIDAD_DEST"].astype(str) == "No").to_numpy(float)
    is_owner_emp = (
        df["SITPROF"].astype(str).str.contains("emplea a otras personas", regex=False).to_numpy(float)
        if "SITPROF" in df.columns
        else np.zeros(len(df))
    )

    return pd.DataFrame({
        # Linear-scaling tail terms (t = +3.93, -3.84, +2.97, +2.14, +2.01 on v24_grand!)
        "STARS_5_X_PAID_NIGHTS": stars_5 * paid_nights,
        "NM_PAID_ALOJA_NO_ETAPAS": (is_nonmkt & gasto_al & (~multi_stage)).astype(float),
        "NM_PAID_ALOJA_ETAPAS": (is_nonmkt & gasto_al & multi_stage).astype(float),
        "EMP_PAID_X_SQRTN": (emp_cnt > 0).astype(float) * sqrt_n,
        "BIENDUR_X_SQRTN": biendur * sqrt_n,
        "LUX_VESSEL_X_SQRTN": is_lux_vess * sqrt_n,
        "IS_YACHT": is_yacht,
        "VIVIENDA_COMPLETA_PER_ADULT": np.where(whole_rental & gasto_al, n / miem15, 0.0),
        # Official INE Aug 2025 ADR & Origin GDP
        "INE_PROV_ADR_LOG": ine_prov_adr_log,
        "OFFICIAL_INE_LODG_EST": np.log1p(np.maximum(ine_lodg_raw, 0.0)),
        "ORIGIN_GDP_PC": orig_gdp,
        # Complete 3-way NACION x Abroad
        "IS_DUAL_NAT_ABROAD": is_ab * is_dual_nat,
        "IS_FOREIGN_ONLY_ABROAD": is_ab * is_for_only,
        "IS_NATURALIZED_ESP_ABROAD": is_ab * f_born * is_esp_only,
        "OUT_EU_DUAL_NAT": out_eu.astype(float) * is_dual_nat,
        "OUT_EU_FOREIGN_ONLY": out_eu.astype(float) * is_for_only,
        # Room-sharing & party economics
        "HOTEL_ROOM_SHARE_FACTOR": np.where(is_hotel, room_share, np.nan),
        "HOTEL_SINGLE_SUPP_SQRTN": ((miem == 1.0) & is_paq & is_hotel).astype(float) * sqrt_n,
        "SINGLE_PARENT_PAID_MKT": ((miem15 == 1.0) & (miem_kids >= 1.0) & (~is_nonmkt) & paid_lodg).astype(float),
        "LARGE_PARTY_5PLUS_PAID": ((miem >= 5.0) & paid_lodg).astype(float),
        # Package breadth, fidelity & employer wealth
        "N_PAQ_ITEMS": np.where(is_paq, n_paq_items, 0.0),
        "PAQ_NO_ALOJA_FLAG": paq_no_aloja,
        "IS_FIRST_TIME_DEST": first_time,
        "FIRST_TIME_X_PAID_SQRTN": first_time * np.where(paid_lodg & (~is_nonmkt), sqrt_n, 0.0),
        "IS_EMPLOYER_OWNER": is_owner_emp,
        "PAGO_ALOJA_EMPRESA": pago_al_emp,
    }, index=df_raw.index)


def _clean_dense_matrix(df_raw: pd.DataFrame, include_foreign_born: bool = True) -> np.ndarray:
    """Zero-snooping, zero-fabrication dense feature matrix shared by clean linear priors."""
    df = clean_frame(df_raw, apply_clean=True)
    n = df["NPERNOC"].fillna(0.0).to_numpy(float)
    dur = np.log((n + 1.0) / 6.0)
    is_dom = (df["PAISDEST"].astype(str) == "España").to_numpy(float)
    is_ab = 1.0 - is_dom
    km = dist_km(df)
    log_km_dom = is_dom * np.where(np.isfinite(km), np.log1p(np.maximum(km, 0.0)) - 5.0, 0.0)

    ccaa_num = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce").fillna(-1).astype(int)
    same_ccaa = (is_dom * (ccaa_num.map(CCAA_CODE_TO_NAME).fillna("") == df["CCAADEST"].fillna("")).to_numpy(float))
    dest_coastal = (is_dom * df["PROVDEST"].isin(COASTAL_PROVS).to_numpy(float))
    crossing = non_peninsular_crossing(df)

    ingr_log, ingr_refusal = _ingr_equiv_log_and_flag(df, med_fill=7.2)
    ingr_centered = (ingr_log - 7.2) * (1.0 - ingr_refusal)

    miem = np.maximum(df["MIEMV"].fillna(1.0).to_numpy(float), 1.0)
    truly_solo = ((miem == 1.0) & (df["VIAJA_SOLO"].astype(str) == "Sí")).astype(float).to_numpy()
    non_hh_comp = ((miem == 1.0) & (df["VIAJA_SOLO"].astype(str) == "No")).astype(float).to_numpy()
    paid_market = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING) & df["GASTO_ALOJA"].eq("Sí")).astype(float).to_numpy()
    whole_rental = df["ALOJAPRIN"].astype(str).str.startswith("Vivienda completa").to_numpy(float)

    stars_raw = df["NESTR_PPAL"].map(ORDINAL_MAPS["NESTR_PPAL"]).to_numpy(float)
    is_hotel = (df["ALOJAPRIN"].astype(str) == "Hotel o apartahotel").to_numpy(float)
    stars_centered = np.where(np.isfinite(stars_raw), stars_raw - 3.5, 0.0)
    stars_nosabe = (df["NESTR_PPAL"].astype(str) == "No sabe").astype(float).to_numpy()

    emp_paid = sum(df[c].astype(str).str.contains("Empresa").to_numpy(float) for c in ("PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT"))
    abroad_work = is_ab * (df["TIPOVIAJ"].astype(str) == "Trabajo").to_numpy(float)
    posttrip_miss = df["GRADO_SATISF"].isna().astype(float).to_numpy()
    multi_stage = (df["BLOQUE_ETAPAS"].astype(str) == "Sí").astype(float).to_numpy()

    trans = df["TRANSPRIN"].astype(str)
    aloja = df["ALOJAPRIN"].astype(str)
    is_cruise = ((trans == "Crucero") | (aloja == "Crucero")).astype(float).to_numpy()
    biendur = (df["GASTO_BIENDUR"].astype(str) == "Sí").astype(float).to_numpy()
    n_gasto = (sum((df[c].astype(str) == "Sí").to_numpy(float) for c in GASTO_COLS) - 3.5) / 2.0
    acti_state, n_acti = _acti_clean_and_state(df)
    ant_a_np = (df["ANT_ALOJA"].astype(str) == "No procede").astype(float).to_numpy()
    ant_t_np = (df["ANT_TRANSP"].astype(str) == "No procede").astype(float).to_numpy()

    cols = [
        is_ab,
        log_km_dom,
        same_ccaa,
        dest_coastal,
        crossing,
        ingr_centered,
        ingr_refusal,
        truly_solo,
        non_hh_comp,
        truly_solo * paid_market,
        truly_solo * whole_rental,
        truly_solo * paid_market * dur,
        is_hotel,
        stars_centered,
        stars_centered * dur,
        stars_nosabe,
        emp_paid / 3.0,
        abroad_work,
        posttrip_miss,
        multi_stage,
        is_cruise,
        biendur,
        n_gasto,
        n_acti / 5.0,
        (acti_state == "no_informado").astype(float).to_numpy(),
        ant_a_np,
        ant_t_np,
    ]
    if include_foreign_born:
        f_born_ab = is_ab * (df["PAISNAC"].astype(str) != "España").to_numpy(float)
        cols.append(f_born_ab)
    return np.column_stack(cols)


def _trip_categories(df_raw: pd.DataFrame, include_foreign_born: bool = True) -> pd.DataFrame:
    df = clean_frame(df_raw, apply_clean=True)
    obj_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "str"]
    cats = df[obj_cols].fillna("NA").copy()
    cats["CCAA_RESIDENCIA"] = df["CCAA_RESIDENCIA"].astype(str)
    cats["lodging"] = lodging_regime_v3(df)
    cats["PROVDEST_DOM"] = np.where(df["PAISDEST"] == "España", cats["PROVDEST"], "__ABROAD__")
    cats["CCAADEST_DOM"] = np.where(df["PAISDEST"] == "España", cats["CCAADEST"], "__ABROAD__")
    cats["booking_channel"] = booking_channel_v3(df)
    region = df["PAISDEST"].where(df["PAISDEST"].isin(["España", "Resto de Europa"]), "Outside Europe")
    cats["route_booking"] = region + "|" + cats["booking_channel"]
    cats["route_payer"] = region + "|" + cats["PAGO_TRANS"]

    pairs = [
        ("PAISDEST", "ALOJAPRIN"), ("PAISDEST", "lodging"), ("PAISDEST", "PAQUETE"),
        ("TRANSPRIN", "GASTO_TRANS"), ("ALOJAPRIN", "NESTR_PPAL"), ("ALOJAPRIN", "GASTO_ALOJA"),
        ("PAISDEST", "TRANSPRIN"), ("PAQUETE", "ALOJAPRIN"), ("MOTIV", "ALOJAPRIN"),
        ("PAISDEST", "GASTO_BIENDUR"),
    ]
    for a, b in pairs:
        cats[f"{a}_{b}"] = cats[a] + "|" + cats[b]
    return cats


def _v25_prior_matrix(df_raw: pd.DataFrame) -> np.ndarray:
    """Bounded, NaN-free matrix of verified v25 economic physics + activity polarity terms for GLMs."""
    vp = v25_physics_features(df_raw, apply_clean=True)
    _, af = activity_polarity_features(df_raw, apply_clean=True)
    cols = [
        vp["STARS_5_X_PAID_NIGHTS"].to_numpy(float) / 10.0,
        vp["NM_PAID_ALOJA_NO_ETAPAS"].to_numpy(float),
        vp["NM_PAID_ALOJA_ETAPAS"].to_numpy(float),
        vp["EMP_PAID_X_SQRTN"].to_numpy(float) / 4.0,
        vp["BIENDUR_X_SQRTN"].to_numpy(float) / 4.0,
        vp["LUX_VESSEL_X_SQRTN"].to_numpy(float) / 4.0,
        vp["IS_YACHT"].to_numpy(float),
        np.clip(vp["VIVIENDA_COMPLETA_PER_ADULT"].to_numpy(float) / 10.0, 0.0, 5.0),
        np.nan_to_num(vp["INE_PROV_ADR_LOG"].to_numpy(float), nan=0.0),
        vp["OFFICIAL_INE_LODG_EST"].to_numpy(float) / 5.0,
        (vp["ORIGIN_GDP_PC"].to_numpy(float) - 30.0) / 10.0,
        vp["IS_DUAL_NAT_ABROAD"].to_numpy(float),
        vp["IS_FOREIGN_ONLY_ABROAD"].to_numpy(float),
        vp["IS_NATURALIZED_ESP_ABROAD"].to_numpy(float),
        vp["OUT_EU_DUAL_NAT"].to_numpy(float),
        vp["OUT_EU_FOREIGN_ONLY"].to_numpy(float),
        np.where(np.isfinite(vp["HOTEL_ROOM_SHARE_FACTOR"].to_numpy(float)), vp["HOTEL_ROOM_SHARE_FACTOR"].to_numpy(float), 0.5),
        vp["HOTEL_SINGLE_SUPP_SQRTN"].to_numpy(float) / 4.0,
        vp["SINGLE_PARENT_PAID_MKT"].to_numpy(float),
        vp["LARGE_PARTY_5PLUS_PAID"].to_numpy(float),
        vp["N_PAQ_ITEMS"].to_numpy(float) / 4.0,
        vp["PAQ_NO_ALOJA_FLAG"].to_numpy(float),
        vp["IS_FIRST_TIME_DEST"].to_numpy(float),
        vp["FIRST_TIME_X_PAID_SQRTN"].to_numpy(float) / 4.0,
        vp["IS_EMPLOYER_OWNER"].to_numpy(float),
        vp["PAGO_ALOJA_EMPRESA"].to_numpy(float),
        np.nan_to_num(af["N_HIGH_SPEND_ACTI"].to_numpy(float), nan=0.0) / 4.0,
        np.nan_to_num(af["IS_FAMILIA_ACTI"].to_numpy(float), nan=0.0),
    ]
    return np.column_stack(cols)


class PayerPoissonPrior:
    """Regularized Poisson GLM predicting spending rate per duration unit (domestic-gated dist)."""

    SLOPES_DUR = ["lodging", "PAISDEST", "TRANSPRIN", "PAQUETE"]
    SLOPES_DIST = ["lodging", "TRANSPRIN", "PAQUETE"]
    WEIGHT_POWER = 2
    SHARING_SCALE = 1.0

    def __init__(
        self,
        alpha: float = 0.004,
        duration_mode: str = "sqrt",
        min_frequency: int = 5,
        include_foreign_born: bool = True,
        include_abroad_lux: bool = False,
        include_v25_physics: bool = False,
        include_v36_sharing: bool = False,
        tweedie_power: float = 1.0,
    ):
        self.alpha = alpha
        self.duration_mode = duration_mode
        self.min_frequency = min_frequency
        self.include_foreign_born = include_foreign_born
        self.include_abroad_lux = include_abroad_lux
        self.include_v25_physics = include_v25_physics
        self.include_v36_sharing = include_v36_sharing
        self.tweedie_power = tweedie_power
        self.fixed_enc = None
        self.dur_enc = None
        self.dist_enc = None
        self.model = None

    def _category_terms(self, cats, dur):
        fixed = self.fixed_enc.transform(cats)
        slopes = self.dur_enc.transform(cats[self.SLOPES_DUR]).multiply(dur)
        return fixed, slopes

    def _design(self, df_raw: pd.DataFrame, cats: pd.DataFrame):
        n = df_raw["NPERNOC"].to_numpy(float)[:, None]
        dur = np.log((n + 1.0) / 6.0)
        is_dom = (df_raw["PAISDEST"].astype(str) == "España").to_numpy(float)[:, None]
        dist_dom = is_dom * np.log1p(np.nan_to_num(dist_km(df_raw), nan=0.0)[:, None] / 250.0)
        dense = csr_matrix(_clean_dense_matrix(df_raw, include_foreign_born=self.include_foreign_born))
        parts = [
            *self._category_terms(cats, dur),
            self.dist_enc.transform(cats[self.SLOPES_DIST]).multiply(dist_dom),
            dense,
        ]
        if self.include_abroad_lux:
            parts.append(csr_matrix(abroad_luxury_domain_features(df_raw, apply_clean=True).to_numpy(float)))
        if self.include_v25_physics:
            parts.append(csr_matrix(_v25_prior_matrix(df_raw)))
        if self.include_v36_sharing:
            parts.append(csr_matrix(self.SHARING_SCALE * v36_payer_sharing_matrix(df_raw)))
        return hstack(parts, format="csr")

    def _categories(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        return _trip_categories(X_raw, include_foreign_born=self.include_foreign_born)

    def fit(self, X_raw: pd.DataFrame, y: np.ndarray):
        cats = self._categories(X_raw)
        self.fixed_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency).fit(cats)
        self.dur_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency).fit(cats[self.SLOPES_DUR])
        self.dist_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency).fit(cats[self.SLOPES_DIST])
        s = duration_scale(X_raw, self.duration_mode)
        if self.tweedie_power > 1.0:
            self.model = TweedieRegressor(
                power=self.tweedie_power, link="log", alpha=self.alpha,
                solver="newton-cholesky", max_iter=500, tol=1e-5,
            )
        else:
            self.model = PoissonRegressor(alpha=self.alpha, max_iter=2000, tol=1e-6)
        self.model.fit(self._design(X_raw, cats), y / (200.0 * s), sample_weight=s ** self.WEIGHT_POWER)
        return self

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        cats = self._categories(X_raw)
        s = duration_scale(X_raw, self.duration_mode)
        return np.maximum(self.model.predict(self._design(X_raw, cats)) * 200.0 * s, 10.0)


class CleanNightlyRidgePrior:
    """Clean additive fixed + duration-dependent Ridge prior with zero snooped/fabricated tables."""

    SHARING_SCALE = 1.0
    FIXED_ABROAD_EFFECTS = True

    def __init__(
        self,
        alpha: float = 10.0,
        slope_mode: str = "sqrt",
        include_foreign_born: bool = True,
        include_abroad_lux: bool = False,
        include_v25_physics: bool = False,
        include_v35_sharing: bool = False,
        include_v36_sharing: bool = False,
        irls_delta: float = 0.0,
        irls_iters: int = 0,
        wls_gamma: float = 0.0,
    ):
        self.alpha = alpha
        self.slope_mode = slope_mode
        self.include_foreign_born = include_foreign_born
        self.include_abroad_lux = include_abroad_lux
        self.include_v25_physics = include_v25_physics
        self.include_v35_sharing = include_v35_sharing
        self.include_v36_sharing = include_v36_sharing
        self.irls_delta = irls_delta
        self.irls_iters = irls_iters
        self.wls_gamma = wls_gamma
        self.fixed_enc = None
        self.nightly_enc = None
        self.model = None

    def _fixed_nightly_cats(self, df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = clean_frame(df_raw, apply_clean=True)
        cats = _trip_categories(df_raw, include_foreign_born=self.include_foreign_born)
        miem = np.maximum(df["MIEMV"].fillna(1.0).to_numpy(float), 1.0)
        solo_flag = np.where(df["VIAJA_SOLO"].eq("No aplicable"), "na", np.where((miem == 1.0) & df["VIAJA_SOLO"].eq("Sí"), "solo", "shared"))
        is_cruise = ((df["TRANSPRIN"].astype(str) == "Crucero") | (df["ALOJAPRIN"].astype(str) == "Crucero")).astype(int).astype(str)

        fixed = pd.DataFrame({
            "PAISDEST": cats["PAISDEST"],
            "PROVDEST_DOM": cats["PROVDEST_DOM"],
            "TRANSPRIN": cats["TRANSPRIN"],
            "PAISDEST_TRANSPRIN": cats["PAISDEST_TRANSPRIN"],
            "PAISDEST_GASTO_BIENDUR": cats["PAISDEST_GASTO_BIENDUR"],
            "route_booking": cats["route_booking"],
            "route_payer": cats["route_payer"],
            "PAQUETE": cats["PAQUETE"],
            "LOW_COST": cats["LOW_COST"],
            "AVE": cats["AVE"],
            "GASTO_BIENDUR": cats["GASTO_BIENDUR"],
            "GASTO_TRANS": cats["GASTO_TRANS"],
            "GASTO_ACT": cats["GASTO_ACT"],
            "GASTO_PAQ": cats["GASTO_PAQ"],
            "ANT_TRANSP": cats["ANT_TRANSP"],
            "ANT_PAQ": cats["ANT_PAQ"],
            "PAQ_ACT": cats["PAQ_ACT"],
            "BLOQUE_ETAPAS": cats["BLOQUE_ETAPAS"],
            "FIDELIDAD_DEST": cats["FIDELIDAD_DEST"],
            "IS_CRUISE": is_cruise,
        }, index=df.index)

        nightly = pd.DataFrame({
            "PAISDEST": cats["PAISDEST"],
            "PROVDEST_DOM": cats["PROVDEST_DOM"],
            "ALOJAPRIN": cats["ALOJAPRIN"],
            "lodging": cats["lodging"],
            "PAISDEST_lodging": cats["PAISDEST_lodging"],
            "PAQUETE": cats["PAQUETE"],
            "PAGO_ALOJA": cats["PAGO_ALOJA"],
            "TIPOVIAJ": cats["TIPOVIAJ"],
            "NESTR_PPAL": cats["NESTR_PPAL"],
            "GASTO_BAREST": cats["GASTO_BAREST"],
            "INGR_HOG": cats["INGR_HOG"],
            "FIDELIDAD_DEST": cats["FIDELIDAD_DEST"],
            "SOLO_ALOJA_TYPE": pd.Series(solo_flag, index=df.index) + "|" + cats["ALOJAPRIN"] + "|" + cats["GASTO_ALOJA"],
            "STARS_PAIS": cats["NESTR_PPAL"] + "|" + cats["PAISDEST"],
            "IS_CRUISE": is_cruise,
        }, index=df.index)
        return fixed, nightly

    def _design(self, df_raw: pd.DataFrame, fixed: pd.DataFrame, nightly: pd.DataFrame):
        n = df_raw["NPERNOC"].to_numpy(float)[:, None]
        dense = csr_matrix(_clean_dense_matrix(df_raw, include_foreign_born=self.include_foreign_born))
        M_f = self.fixed_enc.transform(fixed)
        M_n = self.nightly_enc.transform(nightly)
        exp_sqrt = (n / 5.0) ** 0.5
        if self.slope_mode == "sqrt":
            parts = [M_f, dense, M_n.multiply(exp_sqrt), csr_matrix(exp_sqrt)]
        elif self.slope_mode == "concave":
            exp_log = np.log1p(n / 5.0)
            parts = [M_f, dense, M_n.multiply(exp_sqrt), M_n.multiply(exp_log), csr_matrix(exp_sqrt), csr_matrix(exp_log)]
        else:
            raise ValueError(f"Unknown slope_mode: {self.slope_mode}")
        if self.include_abroad_lux:
            f2 = abroad_luxury_domain_features(df_raw, apply_clean=True).to_numpy(float)
            if self.FIXED_ABROAD_EFFECTS:
                parts.append(csr_matrix(f2))
            parts.append(csr_matrix(f2[:, [0, 1, 2, 3, 5, 6]] * exp_sqrt))
        if self.include_v25_physics:
            v25 = _v25_prior_matrix(df_raw)
            # Add rate-shifter slopes alongside fixed shifts
            rate_idx = [4, 5, 6, 9, 11, 12, 22, 26, 27]
            parts.extend([csr_matrix(v25), csr_matrix(v25[:, rate_idx] * exp_sqrt)])
        if self.include_v35_sharing:
            parts.append(csr_matrix(self.SHARING_SCALE * v35_prior_sharing_matrix(df_raw)))
        if self.include_v36_sharing:
            parts.append(csr_matrix(self.SHARING_SCALE * v36_prior_sharing_matrix(df_raw)))
        return hstack(parts, format="csr")

    def fit(self, X_raw: pd.DataFrame, y: np.ndarray):
        fixed, nightly = self._fixed_nightly_cats(X_raw)
        self.fixed_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(fixed)
        self.nightly_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(nightly)
        X_d = self._design(X_raw, fixed, nightly)
        self.model = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-7)
        self.model.fit(X_d, y)
        if self.irls_delta > 0.0 and self.irls_iters > 0:
            pred_cur = np.maximum(self.model.predict(X_d), 10.0)
            for _ in range(int(self.irls_iters)):
                r = y - pred_cur
                sc = np.maximum(pred_cur, 50.0) ** 0.85
                mad = float(np.median(np.abs(r) / sc)) + 1e-9
                z = np.abs(r) / (1.4826 * mad * sc)
                w = 1.0 / np.maximum(1.0, z / float(self.irls_delta))
                if self.wls_gamma > 0.0:
                    w = w * ((np.clip(pred_cur, 50.0, 4000.0) / 500.0) ** (-float(self.wls_gamma)))
                w = w / max(float(np.mean(w)), 1e-12)
                self.model = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-7)
                self.model.fit(X_d, y, sample_weight=w)
                pred_cur = np.maximum(self.model.predict(X_d), 10.0)
        return self

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        fixed, nightly = self._fixed_nightly_cats(X_raw)
        return np.maximum(self.model.predict(self._design(X_raw, fixed, nightly)), 10.0)


# Compatibility aliases
CompactNightlyRidgePrior = CleanNightlyRidgePrior
FixedNightlyRidgePrior = CleanNightlyRidgePrior


def v31_domain_features(df_raw: pd.DataFrame, validate: bool = False) -> pd.DataFrame:
    """Clean, bug-fixed, LOGO-pruned & collinearity-consolidated v31 domain features.

    Backed by docs/eda-full-report.md (Sections 1-5) and Wave 3G LOGO ablations:
    - Excludes harmful G15 apartment-sharing duplicates and external G12 INE ADR lookups.
    - Fixes SITPROF ('emplea a otras personas') and normalized TRANSPRIN ('Autobús').
    - Consolidates collinear |r|>=0.98 duplicates (duration-scaled Yacht/Cruise, LOG_MH_CAP8, ACTI_TIER_*).
    - Applies verified within-archetype empirical duration exponents (fixing Simpson's Paradox).
    """
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    out = pd.DataFrame(index=df_raw.index)
    vp = v25_physics_features(df_raw, apply_clean=False, native_na_applicable=True)
    _, af = activity_polarity_features(df_raw, apply_clean=False, native_na_applicable=True)

    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sqrt_n = np.sqrt(n + 5.0)
    aloja = df["ALOJAPRIN"].astype(str)
    pais = df["PAISDEST"].astype(str)
    trans = df["TRANSPRIN"].astype(str)
    is_dom = (pais == "España").to_numpy(float)
    is_eu = (pais == "Resto de Europa").to_numpy(float)
    out_eu = (~pais.isin(["España", "Resto de Europa"])).to_numpy(float)
    is_ab = 1.0 - is_dom
    gasto_al = (df["GASTO_ALOJA"].astype(str) == "Sí").to_numpy(float)
    gasto_tr = (df["GASTO_TRANS"].astype(str) == "Sí").to_numpy(float)
    gasto_re = (df["GASTO_RESTO"].astype(str) == "Sí").to_numpy(float)
    gasto_ac = (df["GASTO_ACT"].astype(str) == "Sí").to_numpy(float)
    is_paq = (df["PAQUETE"].astype(str) == "Sí").to_numpy(float)
    is_hotel = (aloja == "Hotel o apartahotel").to_numpy(float)
    is_fam_al = aloja.str.startswith("Viviendas de fam").to_numpy(float)
    whole = aloja.str.startswith("Vivienda completa").to_numpy(float)
    solo = (df["VIAJA_SOLO"].astype(str) == "Sí").to_numpy(float)
    is_nonmkt = df["ALOJAPRIN"].isin(NON_MARKET_LODGING).to_numpy(float)

    # 1. Spending pattern & package consolidation
    out["GASTO_PATTERN"] = df[GASTO_COLS].fillna("N").apply(
        lambda r: "".join("1" if v == "Sí" else "0" for v in r), axis=1
    ).astype(object)
    out["NO_TRANS_EXPENSIVE"] = (1.0 - gasto_tr) * sqrt_n
    out["PAQ_X_RESTO_ACT"] = is_paq * (gasto_re + gasto_ac) * sqrt_n
    paq_combeb = (df["PAQ_COMBEB"].astype(str) == "Sí").to_numpy(float)
    out["PAQ_COMBEB_X_SQRTN"] = paq_combeb * sqrt_n
    out["PAQ_COMBEB_ABROAD"] = paq_combeb * is_ab * sqrt_n
    out["PPAL_TRANSP_PAQ_NO"] = (df["PPAL_TRANSP_PAQ"].astype(str) == "No").to_numpy(float)
    out["N_PAQ_ITEMS"] = vp["N_PAQ_ITEMS"].to_numpy()

    # 2. Booking channel (separating hotel_off vs owner_off vs hotel_web) & lead-time gradients
    ra = df["RESERV_ALOJA"].fillna("").astype(str).str.lower()
    aloja_ch = np.select(
        [
            ra.str.contains("agencia de viajes", regex=False) & ra.str.contains("web", regex=False),
            ra.str.contains("agencia de viajes", regex=False),
            ra.str.contains("inmobiliaria", regex=False),
            ra.str.contains("airbnb", regex=False) | ra.str.startswith("a través de plataforma"),
            ra.str.contains("hotel", regex=False) & ra.str.contains("web", regex=False),
            ra.str.contains("hotel", regex=False),
            ra.str.contains("propietario", regex=False) & ra.str.contains("web", regex=False),
            ra.str.contains("propietario", regex=False),
            ra == "no sabe",
        ],
        [
            "ag_web", "ag_off", "inmob", "platform",
            "hotel_web", "hotel_off", "owner_web", "owner_off", "no_sabe",
        ],
        default="na",
    )
    out["ALOJA_CHANNEL_V2"] = pd.Series(aloja_ch, index=df_raw.index, dtype=object)
    d_al = df["ANT_ALOJA"].map(ANT_DAYS_MAP).to_numpy(float)
    d_tr = df["ANT_TRANSP"].map(ANT_DAYS_MAP).to_numpy(float)
    d_pq = df["ANT_PAQ"].map(ANT_DAYS_MAP).to_numpy(float)
    max_d = np.fmax(np.fmax(d_al, d_tr), d_pq)
    out["ANT_MAX_LOGDAYS"] = np.where(np.isfinite(max_d), np.log1p(max_d), np.nan)
    out["ANT_TRANSP_X_SQRTN"] = np.where(np.isfinite(d_tr), np.log1p(d_tr) * sqrt_n, 0.0)

    # 3. Consolidated Activity Tiers (replaces 26 noisy raw ACTI_* flags)
    def _cnt(cols):
        return sum((df[c].astype(str) == "Sí").to_numpy(float) for c in cols if c in df.columns)

    out["ACTI_TIER_LUX"] = _cnt(["ACTI_JUEGOS", "ACTI_NAVEGA", "ACTI_RELAX", "ACTI_GOLF"])
    out["ACTI_TIER_CULT"] = _cnt(["ACTI_VISITASCULTU", "ACTI_CIUDADES", "ACTI_COMPRAS", "ACTI_TEMATICOS", "ACTI_ESPECDEPOR", "ACTI_GASTRO"])
    out["ACTI_TIER_LOW"] = _cnt(["ACTI_FAMILIA", "ACTI_CAZA"])
    out["N_ABROAD_TAIL_ACTI"] = is_ab * _cnt([
        "ACTI_COMPRAS", "ACTI_AREASNATU", "ACTI_SENDER", "ACTI_NAVEGA",
        "ACTI_ESPECULTU", "ACTI_CIUDADES", "ACTI_VISITASCULTU",
    ]) * sqrt_n
    out["ACTI_NAVEGA_SQRTN"] = _cnt(["ACTI_NAVEGA"]) * sqrt_n
    out["ACTI_ESPECDEPOR_SQRTN"] = _cnt(["ACTI_ESPECDEPOR"]) * sqrt_n
    out["N_HIGH_SPEND_ACTI"] = af["N_HIGH_SPEND_ACTI"].to_numpy()

    # 4. Duration, Stars, Luxury Vessels (duration-scaled), and Household Cap
    out["STARS_5_X_PAID_NIGHTS"] = vp["STARS_5_X_PAID_NIGHTS"].to_numpy()
    out["IS_DUAL_NAT_ABROAD"] = vp["IS_DUAL_NAT_ABROAD"].to_numpy()
    out["IS_FOREIGN_ONLY_ABROAD"] = vp["IS_FOREIGN_ONLY_ABROAD"].to_numpy()
    out["BIENDUR_X_SQRTN"] = vp["BIENDUR_X_SQRTN"].to_numpy()
    is_cruise = ((trans == "Crucero") | (aloja == "Crucero")).to_numpy(float)
    is_yacht = trans.str.startswith("Embarcación").to_numpy(float)
    out["IS_CRUISE_X_SQRTN"] = is_cruise * sqrt_n
    out["IS_YACHT_X_SQRTN"] = is_yacht * sqrt_n

    paid_n = np.where((is_nonmkt < 0.5) & ((gasto_al > 0.5) | (df["PAQ_ALOJA"].astype(str) == "Sí")), n, 0.0)
    out["PAID_N_LIN20"] = np.minimum(paid_n, 20.0)
    out["PAID_N_OVER20"] = np.maximum(paid_n - 20.0, 0.0)
    out["IS_FIRST_TIME_DEST"] = vp["IS_FIRST_TIME_DEST"].to_numpy()
    out["LOG_MH_CAP8"] = np.log1p(np.minimum(pd.to_numeric(df["MH"], errors="coerce").fillna(2.0).to_numpy(float), 8.0))
    df_cl = clean_frame(df_raw, apply_clean=True)
    out["FIDELIDAD_4STATE"] = df_cl["FIDELIDAD_DEST"].astype(object)

    # 5. Deep Forensic Raw Features (normalized 'Autobús' & exact SITPROF employer string)
    raw_pred_cols = [c for c in df_raw.columns if c not in ("ANYO", "MES", "ID", "GASTOFI_TOTAL")]
    out["N_NON_NA_ROW"] = df_raw[raw_pred_cols].notna().sum(axis=1).to_numpy(float)
    is_bus = (trans == "Autobús").to_numpy(float)
    out["IS_BUS_PAQ_OR_HOTEL"] = is_bus * np.maximum(is_paq, is_hotel) * sqrt_n
    out["FULL_SERVICE_AIR_SQRTN"] = ((trans == "Transporte aéreo") & (df["LOW_COST"].astype(str) == "No")).to_numpy(float) * sqrt_n
    out["AVE_TRAIN_FLAG"] = ((trans == "Tren") & (df["AVE"].astype(str) == "Sí")).to_numpy(float)
    out["RICH_BEACH_HOLIDAY"] = (
        (df["MOTIV"].astype(str) == "Turismo de sol y playa")
        & (df["INGR_HOG"].astype(str) == "5000 euros o más")
    ).to_numpy(float) * sqrt_n
    rp = df["RESERV_PAQ"].fillna("").astype(str).str.lower()
    out["RESERV_PAQ_OFFLINE"] = rp.str.contains("presencial", regex=False).to_numpy(float) * sqrt_n
    out["RESERV_PAQ_NOSABE"] = (rp == "no sabe").to_numpy(float)
    is_owner = vp["IS_EMPLOYER_OWNER"].to_numpy(float)
    out["IS_EMPLOYER_OWNER"] = is_owner
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]
    n_acti = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in acti_cols)
    out["OWNER_ACTIVE_SQRTN"] = is_owner * (n_acti >= 3.0).astype(float) * sqrt_n
    out["VIAJA_COMPTRABAJO_FLAG"] = (df["VIAJA_COMPTRABAJO"].astype(str) == "Sí").to_numpy(float)
    edad = pd.to_numeric(df["EDAD"], errors="coerce").fillna(45.0).to_numpy(float)
    out["EDAD_PEAK_55_64"] = ((edad >= 55.0) & (edad <= 64.0)).astype(float)
    out["EDAD_YOUNG_LT25"] = (edad <= 24.0).astype(float)

    # 6. Big-EDA Structural Physics (within-archetype duration exponents, Spain vs Abroad sharing, VFR, Islands)
    emp_exp = np.where(
        (is_eu > 0.5) & (is_fam_al > 0.5), 0.45,
        np.where(
            (out_eu > 0.5) & (is_fam_al > 0.5), 0.78,
            np.where(
                is_hotel > 0.5, 0.74,
                np.where((out_eu > 0.5) & (is_paq > 0.5), 0.68, np.where((is_dom > 0.5) & (whole > 0.5), 0.70, 0.65)),
            ),
        ),
    )
    out["EMPIRICAL_N_POWER"] = np.maximum(n, 1.0) ** emp_exp
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    kids = np.maximum(pd.to_numeric(df["MIEMV_15MENOS"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    out["ABROAD_WITH_KIDS"] = is_ab * (kids > 0.0).astype(float) * sqrt_n
    out["ABROAD_PARTY3PLUS"] = is_ab * (miem >= 3.0).astype(float) * sqrt_n
    out["ABROAD_SOLO_SQRTN"] = is_ab * solo * sqrt_n
    f_born = (df["PAISNAC"].astype(str) != "España").to_numpy(float)
    out["ABROAD_VFR_FOREIGN"] = is_ab * f_born * (1.0 - gasto_al) * (1.0 - is_paq) * sqrt_n
    out["OUT_EU_VIVSEC"] = out_eu * (df["VIVSEC"].astype(str) == "Sí").to_numpy(float)

    prov = df["PROVDEST"].astype(str)
    out["IS_CANARIAS_DEST"] = prov.isin(["Palmas (Las)", "Santa Cruz de Tenerife"]).to_numpy(float) * sqrt_n
    out["IS_BALEARS_DEST"] = (prov == "Balears (Illes)").to_numpy(float) * sqrt_n
    ccaa_res = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce").fillna(-1).astype(int)
    out["IS_NON_PENINSULAR_ORIGIN"] = ccaa_res.isin([4, 5, 18, 19]).to_numpy(float)
    out["ABROAD_AGE55_NOACT"] = is_ab * (edad > 55.0).astype(float) * (1.0 - gasto_ac) * sqrt_n
    out["ABROAD_LONG_GT17"] = is_ab * np.maximum(n - 17.0, 0.0)

    if validate:
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                v = out[c].to_numpy(float)
                assert not np.isinf(v).any(), f"Infinite value in feature: {c}"
                fin = v[np.isfinite(v)]
                assert len(fin) > 0 and len(np.unique(fin)) > 1, f"Dead/constant numeric feature: {c}"
            else:
                assert out[c].nunique(dropna=True) > 1, f"Dead/constant categorical feature: {c}"
    return out


def v32_text_semantic_features(df_raw: pd.DataFrame, include_cat_channel: bool = True, validate: bool = False) -> pd.DataFrame:
    """Semantic sub-attributes extracted from long Spanish survey labels (ALOJAPRIN, TRANSPRIN, RESERV_*, SITPROF)."""
    df = clean_frame(df_raw, apply_clean=True)
    out = pd.DataFrame(index=df_raw.index)
    trans = df["TRANSPRIN"].astype(str)
    aloja = df["ALOJAPRIN"].astype(str)
    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sqrt_n = np.sqrt(n + 5.0)

    if include_cat_channel:
        ra = df["RESERV_ALOJA"].astype(str).str.lower()
        aloja_ch3 = np.select(
            [
                ra.str.contains("agencia de viajes", regex=False) & ra.str.contains("web", regex=False),
                ra.str.contains("agencia de viajes", regex=False),
                ra.str.contains("inmobiliaria", regex=False) & ra.str.contains("web", regex=False),
                ra.str.contains("inmobiliaria", regex=False),
                ra.str.contains("airbnb", regex=False) | ra.str.startswith("a través de página web"),
                ra.str.contains("hotel", regex=False) & ra.str.contains("web", regex=False),
                ra.str.contains("hotel", regex=False),
                ra.str.contains("propietario", regex=False) & ra.str.contains("web", regex=False),
                ra.str.contains("propietario", regex=False),
                ra == "no sabe",
            ],
            [
                "ag_web", "ag_off", "inmob_web", "inmob_off", "platform",
                "hotel_web", "hotel_off", "owner_web", "owner_off", "no_sabe",
            ],
            default="na",
        )
        out["ALOJA_CHANNEL_V3"] = pd.Series(aloja_ch3, index=df_raw.index, dtype=object)

    # Unified booking modality across RESERV_ALOJA, RESERV_TRANSP, and RESERV_PAQ
    n_online = np.zeros(len(df), dtype=float)
    n_offline = np.zeros(len(df), dtype=float)
    n_agency = np.zeros(len(df), dtype=float)
    for col in ("RESERV_ALOJA", "RESERV_TRANSP", "RESERV_PAQ"):
        s = df[col].astype(str).str.lower()
        n_online += (s.str.contains("web", regex=False) | s.str.contains("app", regex=False) | s.str.contains("airbnb", regex=False)).to_numpy(float)
        n_offline += s.str.contains("presencial", regex=False).to_numpy(float)
        n_agency += s.str.contains("agencia de viajes", regex=False).to_numpy(float)
    out["BOOKING_ONLINE_CNT"] = n_online
    out["BOOKING_OFFLINE_CNT"] = n_offline
    out["BOOKING_AGENCY_CNT"] = n_agency

    # Semantic transport structure (separating luxury/water/rental vs budget ground modes)
    out["TRANS_IS_WATER"] = ((trans == "Crucero") | (trans == "Ferry") | trans.str.startswith("Embarcación")).astype(float)
    out["TRANS_IS_WATER_SQRTN"] = out["TRANS_IS_WATER"].to_numpy() * sqrt_n
    out["TRANS_IS_RENTED_CAR"] = trans.str.contains("alquilados", regex=False).astype(float)
    out["TRANS_IS_BUDGET_GROUND"] = (
        trans.str.contains("compartidos", regex=False) | trans.str.contains("no motorizado", regex=False)
    ).astype(float)

    # Ordered economic price tiers from ALOJAPRIN and SITPROF/RELAECON
    is_nonmkt = df["ALOJAPRIN"].isin(NON_MARKET_LODGING)
    is_core_mkt = (
        aloja.isin(["Hotel o apartahotel", "Viviendas intercambiadas"])
        | aloja.str.startswith("Vivienda completa")
        | aloja.str.startswith("Pensión")
    )
    out["ALOJA_TIER_ORD"] = np.where(
        aloja == "Crucero", 3.0,
        np.where(is_core_mkt, 2.0, np.where(is_nonmkt, 0.0, 1.0)),
    )
    sp = df["SITPROF"].astype(str)
    re = df["RELAECON"].astype(str)
    out["EMPLOYMENT_TIER_ORD"] = np.select(
        [
            sp.str.contains("emplea a otras personas", regex=False),
            sp.str.contains("indefinido", regex=False),
            sp.str.contains("no emplea", regex=False),
            sp.str.contains("eventual", regex=False),
            re == "Jubilado",
        ],
        [5.0, 4.0, 3.0, 2.0, 1.0],
        default=0.0,
    )

    if validate:
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                v = out[c].to_numpy(float)
                assert not np.isinf(v).any(), f"Infinite value in feature: {c}"
                fin = v[np.isfinite(v)]
                assert len(fin) > 0 and len(np.unique(fin)) > 1, f"Dead/constant numeric feature: {c}"
            else:
                assert out[c].nunique(dropna=True) > 1, f"Dead/constant categorical feature: {c}"
    return out


class NightlyRidgeV31Prior(CleanNightlyRidgePrior):
    """Lean WLS Ridge prior incorporating v31 domain physics for orthogonal PRIOR_N31 meta-features."""

    def __init__(self, alpha: float = 25.0, wls_gamma: float = 0.50, slope_mode: str = "sqrt"):
        super().__init__(
            alpha=alpha,
            slope_mode=slope_mode,
            include_foreign_born=True,
            include_abroad_lux=True,
            include_v25_physics=True,
        )
        self.wls_gamma = wls_gamma

    def _fixed_nightly_cats(self, df_raw: pd.DataFrame):
        fixed, nightly = super()._fixed_nightly_cats(df_raw)
        v = v31_domain_features(df_raw)
        df = clean_frame(df_raw, apply_clean=True)
        fixed, nightly = fixed.copy(), nightly.copy()
        fixed["ALOJA_CHANNEL_V2"] = v["ALOJA_CHANNEL_V2"].astype(str)
        fixed["RESERV_PAQ"] = df["RESERV_PAQ"].astype(str)
        fixed["PAQ_COMBEB"] = df["PAQ_COMBEB"].astype(str)
        nightly["ALOJA_CHANNEL_V2"] = v["ALOJA_CHANNEL_V2"].astype(str)
        nightly["PAQ_COMBEB"] = df["PAQ_COMBEB"].astype(str)
        return fixed, nightly

    def _v31_dense(self, df_raw: pd.DataFrame) -> np.ndarray:
        v = v31_domain_features(df_raw)
        cols = [
            v["NO_TRANS_EXPENSIVE"].to_numpy(float) / 4.0,
            v["PAQ_X_RESTO_ACT"].to_numpy(float) / 4.0,
            v["PAQ_COMBEB_X_SQRTN"].to_numpy(float) / 4.0,
            v["PAQ_COMBEB_ABROAD"].to_numpy(float) / 4.0,
            v["ANT_TRANSP_X_SQRTN"].to_numpy(float) / 10.0,
            v["ACTI_TIER_LUX"].to_numpy(float),
            v["ACTI_TIER_CULT"].to_numpy(float) / 3.0,
            v["ACTI_TIER_LOW"].to_numpy(float),
            v["N_ABROAD_TAIL_ACTI"].to_numpy(float) / 8.0,
            v["IS_CRUISE_X_SQRTN"].to_numpy(float) / 4.0,
            v["IS_YACHT_X_SQRTN"].to_numpy(float) / 4.0,
            (v["N_NON_NA_ROW"].to_numpy(float) - 65.0) / 10.0,
            v["IS_BUS_PAQ_OR_HOTEL"].to_numpy(float) / 4.0,
            v["FULL_SERVICE_AIR_SQRTN"].to_numpy(float) / 4.0,
            v["RICH_BEACH_HOLIDAY"].to_numpy(float) / 4.0,
            v["IS_EMPLOYER_OWNER"].to_numpy(float),
            v["OWNER_ACTIVE_SQRTN"].to_numpy(float) / 4.0,
            v["EMPIRICAL_N_POWER"].to_numpy(float) / 5.0,
            v["ABROAD_WITH_KIDS"].to_numpy(float) / 4.0,
            v["ABROAD_PARTY3PLUS"].to_numpy(float) / 4.0,
            v["ABROAD_SOLO_SQRTN"].to_numpy(float) / 4.0,
            v["ABROAD_VFR_FOREIGN"].to_numpy(float) / 4.0,
            v["OUT_EU_VIVSEC"].to_numpy(float),
            v["IS_CANARIAS_DEST"].to_numpy(float) / 4.0,
            v["IS_BALEARS_DEST"].to_numpy(float) / 4.0,
            v["IS_NON_PENINSULAR_ORIGIN"].to_numpy(float),
            v["ABROAD_AGE55_NOACT"].to_numpy(float) / 4.0,
        ]
        return np.nan_to_num(np.column_stack(cols), nan=0.0)

    def _design(self, df_raw: pd.DataFrame, fixed: pd.DataFrame, nightly: pd.DataFrame):
        return hstack([super()._design(df_raw, fixed, nightly), csr_matrix(self._v31_dense(df_raw))], format="csr")

    def fit(self, X_raw: pd.DataFrame, y: np.ndarray):
        fixed, nightly = self._fixed_nightly_cats(X_raw)
        self.fixed_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(fixed)
        self.nightly_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(nightly)
        X_des = self._design(X_raw, fixed, nightly)
        if self.wls_gamma > 0.0:
            m0 = Ridge(alpha=self.alpha * 1.5, solver="lsqr", tol=1e-6).fit(X_des, y)
            mu0 = np.clip(m0.predict(X_des), 50.0, 6000.0)
            w = (mu0 / 500.0) ** (-self.wls_gamma)
            w /= w.mean()
            self.model = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-7).fit(X_des, y, sample_weight=w)
        else:
            self.model = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-7).fit(X_des, y)
        return self


class CompactTreeNightlyPrior:
    """Smooth, low-variance Ridge prior built specifically for tree OOF_NIGHTLY_RATE/LOG."""

    def __init__(self, alpha: float = 12.0, include_foreign_born: bool = True):
        self.alpha = alpha
        self.include_foreign_born = include_foreign_born
        self.fixed_enc = None
        self.nightly_enc = None
        self.model = None

    def _mats(self, df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = clean_frame(df_raw, apply_clean=True)
        pais = df["PAISDEST"].astype(str)
        lodg = lodging_regime_v3(df).astype(str)
        bch = booking_channel_v3(df).astype(str)
        is_cr = ((df["TRANSPRIN"].astype(str) == "Crucero") | (df["ALOJAPRIN"].astype(str) == "Crucero")).astype(int).astype(str)
        mkt = np.where(df["ALOJAPRIN"].isin(NON_MARKET_LODGING), "nonmarket", "market")
        miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
        solo = np.where(df["VIAJA_SOLO"].eq("No aplicable"), "na", np.where((miem == 1.0) & df["VIAJA_SOLO"].eq("Sí"), "1", "0"))
        region = df["PAISDEST"].where(df["PAISDEST"].isin(["España", "Resto de Europa"]), "Outside Europe")

        fixed_d = {
            "PAISDEST": pais,
            "TRANSPRIN": df["TRANSPRIN"].astype(str),
            "PAIS_TR": pais + "|" + df["TRANSPRIN"].astype(str),
            "ROUTE_BCH": region + "|" + bch,
            "ROUTE_PAY": region + "|" + df["PAGO_TRANS"].astype(str),
            "PAQUETE": df["PAQUETE"].astype(str),
            "LOW_COST": df["LOW_COST"].astype(str),
            "GASTO_BIENDUR": df["GASTO_BIENDUR"].astype(str),
            "GASTO_TRANS": df["GASTO_TRANS"].astype(str),
            "GASTO_ACT": df["GASTO_ACT"].astype(str),
            "GASTO_PAQ": df["GASTO_PAQ"].astype(str),
            "IS_CRUISE": is_cr,
            "POSTTRIP_SURVEY_MISSING": df["GRADO_SATISF"].isna().astype(int).astype(str),
            "IS_MULTI_STAGE": (df["BLOQUE_ETAPAS"].astype(str) == "Sí").astype(int).astype(str),
        }
        if self.include_foreign_born:
            fixed_d["FOREIGN_BORN_ABROAD"] = ((pais != "España") & (df["PAISNAC"].astype(str) != "España")).astype(int).astype(str)

        nightly_d = {
            "PAISDEST": pais,
            "ALOJAPRIN": df["ALOJAPRIN"].astype(str),
            "lodging": lodg,
            "PAIS_LODG": pais + "|" + lodg,
            "PAQUETE": df["PAQUETE"].astype(str),
            "PAGO_ALOJA": df["PAGO_ALOJA"].astype(str),
            "TIPOVIAJ": df["TIPOVIAJ"].astype(str),
            "NESTR_PPAL": df["NESTR_PPAL"].astype(str),
            "GASTO_BAREST": df["GASTO_BAREST"].astype(str),
            "INGR_HOG": df["INGR_HOG"].astype(str),
            "INGR_MKT": df["INGR_HOG"].astype(str) + "|" + pd.Series(mkt, index=df.index),
            "SOLO_GA": pd.Series(solo, index=df.index) + "|" + df["GASTO_ALOJA"].astype(str),
            "STARS_PAIS": df["NESTR_PPAL"].astype(str) + "|" + pais,
            "IS_CRUISE": is_cr,
        }
        return pd.DataFrame(fixed_d, index=df.index), pd.DataFrame(nightly_d, index=df.index)

    def _design(self, df_raw: pd.DataFrame, fixed: pd.DataFrame, nightly: pd.DataFrame):
        n = df_raw["NPERNOC"].to_numpy(float)[:, None]
        exp = (n / 5.0) ** 0.5
        is_dom = (df_raw["PAISDEST"].astype(str) == "España").to_numpy(float)[:, None]
        km = dist_km(df_raw)[:, None]
        km_dom = is_dom * np.where(np.isfinite(km), np.log1p(np.maximum(km, 0.0)) - 5.0, 0.0)
        return hstack(
            [self.fixed_enc.transform(fixed), csr_matrix(km_dom), self.nightly_enc.transform(nightly).multiply(exp), csr_matrix(exp)],
            format="csr",
        )

    def fit(self, X_raw: pd.DataFrame, y: np.ndarray):
        fixed, nightly = self._mats(X_raw)
        self.fixed_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(fixed)
        self.nightly_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(nightly)
        self.model = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-7).fit(self._design(X_raw, fixed, nightly), y)
        return self

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        fixed, nightly = self._mats(X_raw)
        return np.maximum(self.model.predict(self._design(X_raw, fixed, nightly)), 10.0)


class HierarchicalTargetEncoder:
    """Leak-free domestic-separated EB target encoding (zero 'Extranjero' .first() bug)."""

    BASE_COLS = ["HTE_CCAA_DOM", "HTE_PROV_DOM", "HTE_PAIS_ALOJA_REG"]
    V25_EXTRA_COLS = ["HTE_TRIP_REG", "HTE_CCAA_ALOJA", "HTE_ALOJA", "OOF_PAL_JENSEN", "OOF_PAL_STD"]

    def __init__(
        self,
        m_parent: float = 5.0,
        m_child: float = 15.0,
        duration_mode: str = "sqrt",
        enhanced_v25: bool = False,
        abroad_fallback: bool = False,
    ):
        self.m_parent = m_parent
        self.m_child = m_child
        self.duration_mode = duration_mode
        self.enhanced_v25 = enhanced_v25
        self.abroad_fallback = abroad_fallback
        self.CHILD_COLS = list(self.BASE_COLS) + (list(self.V25_EXTRA_COLS) if enhanced_v25 else [])

    @staticmethod
    def _make_keys(df_raw: pd.DataFrame) -> pd.DataFrame:
        df = clean_frame(df_raw, apply_clean=True)
        pais = df["PAISDEST"].astype(str)
        aloja = df["ALOJAPRIN"].astype(str)
        stars = df["NESTR_PPAL"].astype(str)
        lodg_reg = lodging_regime_v3(df).astype(str)
        trans = df["TRANSPRIN"].astype(str)
        paq = df["PAQUETE"].astype(str)
        return pd.DataFrame({
            "IS_DOM": (pais == "España").to_numpy(),
            "PARENT_PAIS": pais,
            "CCAADEST": df["CCAADEST"].astype(str),
            "PROVDEST": df["PROVDEST"].astype(str),
            "ALOJAPRIN": aloja,
            "PAIS_ALOJA_REG": pais + "|" + aloja + "|" + lodg_reg,
            "TRIP_REG": pais + "|" + trans + "|" + paq,
            "CCAA_ALOJA": df["CCAADEST"].astype(str) + "|" + aloja,
            "PAIS_ALOJA_STARS": pais + "|" + aloja + "|" + stars,
        }, index=df_raw.index)

    def _fit_maps(self, k_df: pd.DataFrame, rate: np.ndarray, w: np.ndarray):
        gmean = float(np.average(rate, weights=w))
        w_unit = float(np.mean(w))

        # 1. Parent continent/country rates (all rows)
        tmp_p = pd.DataFrame({"p": k_df["PARENT_PAIS"].to_numpy(), "wr": rate * w, "w": w})
        p_map = (tmp_p.groupby("p")["wr"].sum() + self.m_parent * w_unit * gmean) / (
            tmp_p.groupby("p")["w"].sum() + self.m_parent * w_unit
        )

        # 2. Domestic-only CCAA & Province hierarchy (PROVDEST -> CCAADEST -> dom_mean)
        is_dom = k_df["IS_DOM"].to_numpy(bool)
        if is_dom.any():
            dom_mean = float(np.average(rate[is_dom], weights=w[is_dom]))
            tmp_c = pd.DataFrame({"c": k_df["CCAADEST"].to_numpy()[is_dom], "wr": (rate * w)[is_dom], "w": w[is_dom]})
            ccaa_map = (tmp_c.groupby("c")["wr"].sum() + self.m_child * w_unit * dom_mean) / (
                tmp_c.groupby("c")["w"].sum() + self.m_child * w_unit
            )
            tmp_pr = pd.DataFrame({
                "pr": k_df["PROVDEST"].to_numpy()[is_dom],
                "c": k_df["CCAADEST"].to_numpy()[is_dom],
                "wr": (rate * w)[is_dom],
                "w": w[is_dom],
            })
            pr_parent = tmp_pr.groupby("pr")["c"].first().map(ccaa_map).fillna(dom_mean)
            prov_map = (tmp_pr.groupby("pr")["wr"].sum() + self.m_child * w_unit * pr_parent) / (
                tmp_pr.groupby("pr")["w"].sum() + self.m_child * w_unit
            )
        else:
            dom_mean = gmean
            ccaa_map = pd.Series(dtype=float)
            prov_map = pd.Series(dtype=float)

        def _fit_child(col: str, shrink_to_global: bool = False):
            tmp = pd.DataFrame({"k": k_df[col].to_numpy(), "p": k_df["PARENT_PAIS"].to_numpy(), "wr": rate * w, "w": w})
            if shrink_to_global:
                parent_val = gmean
            else:
                parent_val = tmp.groupby("k")["p"].first().map(p_map).fillna(gmean)
            return (tmp.groupby("k")["wr"].sum() + self.m_child * w_unit * parent_val) / (
                tmp.groupby("k")["w"].sum() + self.m_child * w_unit
            )

        pal_map = _fit_child("PAIS_ALOJA_REG", shrink_to_global=False)
        extras = {}
        if self.enhanced_v25:
            extras["trip_reg"] = _fit_child("TRIP_REG", shrink_to_global=False)
            extras["ccaa_aloja"] = _fit_child("CCAA_ALOJA", shrink_to_global=False)
            extras["aloja"] = _fit_child("ALOJAPRIN", shrink_to_global=True)
            # Second-moment / Jensen skewness features per PAIS|ALOJA|STARS
            log_r = np.log1p(np.maximum(rate, 0.0))
            g_log = float(np.average(log_r, weights=w))
            g_exp = float(np.expm1(g_log))
            g_jensen = float(max(gmean - g_exp, 0.0))
            tmp_s = pd.DataFrame({
                "k": k_df["PAIS_ALOJA_STARS"].to_numpy(),
                "r": rate,
                "wr": rate * w,
                "wlr": log_r * w,
                "w": w,
            })
            grp = tmp_s.groupby("k")
            s_w = grp["w"].sum()
            mean_lin = (grp["wr"].sum() + 10.0 * w_unit * gmean) / (s_w + 10.0 * w_unit)
            mean_log = (grp["wlr"].sum() + 10.0 * w_unit * g_log) / (s_w + 10.0 * w_unit)
            extras["jensen"] = np.maximum(mean_lin - np.expm1(mean_log), 0.0)
            extras["g_jensen"] = g_jensen

            res_sq = (rate - float(gmean)) ** 2
            # Better local residual variance around smoothed cell mean
            cell_mean = k_df["PAIS_ALOJA_STARS"].map(mean_lin).fillna(gmean).to_numpy(float)
            sq_err = (rate - cell_mean) ** 2
            g_var = float(np.average(sq_err, weights=w))
            tmp_v = pd.DataFrame({"k": k_df["PAIS_ALOJA_STARS"].to_numpy(), "wv": sq_err * w, "w": w})
            grp_v = tmp_v.groupby("k")
            s_var = (grp_v["wv"].sum() + 12.0 * w_unit * g_var) / (grp_v["w"].sum() + 12.0 * w_unit)
            extras["std"] = np.sqrt(np.maximum(s_var, 0.0))
            extras["g_std"] = float(np.sqrt(max(g_var, 0.0)))

        return gmean, dom_mean, p_map, ccaa_map, prov_map, pal_map, extras

    def _apply_maps(self, k_df: pd.DataFrame, gmean: float, dom_mean: float, p_map, ccaa_map, prov_map, pal_map, extras: dict) -> pd.DataFrame:
        is_dom = k_df["IS_DOM"].to_numpy(bool)
        p_vals = k_df["PARENT_PAIS"].map(p_map).fillna(gmean).to_numpy(dtype=float)

        ccaa_mapped = k_df["CCAADEST"].map(ccaa_map).fillna(dom_mean).to_numpy(dtype=float)
        ccaa_out = np.where(is_dom, ccaa_mapped, p_vals if self.abroad_fallback else np.nan)

        prov_raw = k_df["PROVDEST"].map(prov_map).to_numpy(dtype=float)
        prov_out = np.where(is_dom, np.where(np.isfinite(prov_raw), prov_raw, ccaa_mapped), p_vals if self.abroad_fallback else np.nan)

        pal_raw = k_df["PAIS_ALOJA_REG"].map(pal_map).to_numpy(dtype=float)
        pal_out = np.where(np.isfinite(pal_raw), pal_raw, p_vals)

        data = {
            "HTE_CCAA_DOM": ccaa_out,
            "HTE_PROV_DOM": prov_out,
            "HTE_PAIS_ALOJA_REG": pal_out,
        }
        if self.enhanced_v25:
            tr_raw = k_df["TRIP_REG"].map(extras["trip_reg"]).to_numpy(dtype=float)
            ca_raw = k_df["CCAA_ALOJA"].map(extras["ccaa_aloja"]).to_numpy(dtype=float)
            al_raw = k_df["ALOJAPRIN"].map(extras["aloja"]).to_numpy(dtype=float)
            jen_raw = k_df["PAIS_ALOJA_STARS"].map(extras["jensen"]).to_numpy(dtype=float)
            std_raw = k_df["PAIS_ALOJA_STARS"].map(extras["std"]).to_numpy(dtype=float)
            data["HTE_TRIP_REG"] = np.where(np.isfinite(tr_raw), tr_raw, p_vals)
            data["HTE_CCAA_ALOJA"] = np.where(np.isfinite(ca_raw), ca_raw, p_vals)
            data["HTE_ALOJA"] = np.where(np.isfinite(al_raw), al_raw, gmean)
            data["OOF_PAL_JENSEN"] = np.where(np.isfinite(jen_raw), jen_raw, extras["g_jensen"])
            data["OOF_PAL_STD"] = np.where(np.isfinite(std_raw), std_raw, extras["g_std"])

        return pd.DataFrame(data, index=k_df.index)

    def fit_transform_pair(self, X_raw_tr: pd.DataFrame, y_tr: np.ndarray, X_raw_va: pd.DataFrame, n_folds: int = 5):
        s_tr = duration_scale(X_raw_tr, self.duration_mode)
        rate_tr = y_tr / s_tr
        w_tr = s_tr ** 2
        k_tr = self._make_keys(X_raw_tr)
        k_va = self._make_keys(X_raw_va)
        groups = make_groups(X_raw_tr)

        te_tr = pd.DataFrame(index=X_raw_tr.index, columns=self.CHILD_COLS, dtype=float)
        for itr, iva in grouped_folds(groups, 0, n_folds=n_folds):
            params = self._fit_maps(k_tr.iloc[itr], rate_tr[itr], w_tr[itr])
            te_tr.iloc[iva] = self._apply_maps(k_tr.iloc[iva], *params).to_numpy()

        params_f = self._fit_maps(k_tr, rate_tr, w_tr)
        te_va = self._apply_maps(k_va, *params_f)
        return te_tr, te_va


class GroupedKNNPriorResidual:
    """Course-aligned grouped OOF K=45 distance-weighted KNN on domain space predicting prior residuals."""

    def __init__(self, k: int = 45, duration_mode: str = "sqrt", dist_smooth: float = 0.25):
        self.k = k
        self.duration_mode = duration_mode
        self.dist_smooth = dist_smooth

    @staticmethod
    def _domain_space(df_raw: pd.DataFrame) -> np.ndarray:
        df = clean_frame(df_raw, apply_clean=True)
        pais = df["PAISDEST"].astype(str)
        is_ab = (pais != "España").to_numpy(float)
        out_eu = (~pais.isin(["España", "Resto de Europa"])).to_numpy(float)
        n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
        is_nm = df["ALOJAPRIN"].isin(NON_MARKET_LODGING).to_numpy(float)
        paid_lodg = ((df["GASTO_ALOJA"].astype(str) == "Sí") | (df["PAQ_ALOJA"].astype(str) == "Sí")).to_numpy(float)
        is_hotel = (df["ALOJAPRIN"].astype(str) == "Hotel o apartahotel").to_numpy(float)
        stars = df["NESTR_PPAL"].map(ORDINAL_MAPS["NESTR_PPAL"]).fillna(0.0).to_numpy(float)
        is_paq = (df["PAQUETE"].astype(str) == "Sí").to_numpy(float)
        ingr_log, ingr_ref = _ingr_equiv_log_and_flag(df, med_fill=7.2)
        ingr = np.where(ingr_ref > 0.5, 7.2, ingr_log)
        miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
        emp = sum(df[c].astype(str).str.contains("Empresa").to_numpy(float) for c in ("PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT"))
        trans = df["TRANSPRIN"].astype(str)
        aloja = df["ALOJAPRIN"].astype(str)
        is_lux = ((trans == "Crucero") | (aloja == "Crucero") | trans.str.startswith("Embarcación")).to_numpy(float)
        biendur = (df["GASTO_BIENDUR"].astype(str) == "Sí").to_numpy(float)
        km = np.where(is_ab < 0.5, np.log1p(np.maximum(np.nan_to_num(dist_km(df), nan=150.0), 0.0)), 8.0)
        adr = df["PROVDEST"].map(INE_PROV_ADR_AUG25).fillna(INE_NATIONAL_ADR_AUG25).to_numpy(float)
        adr_log = np.where(is_ab < 0.5, np.log(np.maximum(adr, 1.0) / INE_NATIONAL_ADR_AUG25), 0.35)
        return np.column_stack([
            is_ab * 2.0,
            out_eu * 2.0,
            np.log1p(n),
            paid_lodg * (1.0 - is_nm),
            is_hotel,
            stars * 0.5,
            is_paq * 1.5,
            ingr,
            np.log1p(miem),
            emp,
            is_lux * 2.0,
            biendur * 1.5,
            km,
            adr_log,
        ])

    def fit_transform_pair(
        self,
        X_raw_tr: pd.DataFrame,
        y_tr: np.ndarray,
        prior_tr: np.ndarray,
        X_raw_va: pd.DataFrame,
        n_folds: int = 5,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        s_tr = duration_scale(X_raw_tr, self.duration_mode)
        resid_rate = (y_tr - prior_tr) / np.maximum(s_tr, 1.0)
        Z_tr = self._domain_space(X_raw_tr)
        Z_va = self._domain_space(X_raw_va)
        groups = make_groups(X_raw_tr)

        cols = ["OOF_KNN_RESID_K45", "OOF_KNN_LOCAL_DISP_K45"]
        out_tr = pd.DataFrame(index=X_raw_tr.index, columns=cols, dtype=float)

        def _fit_query(z_fit, r_fit, z_q):
            sc = StandardScaler().fit(z_fit)
            zf_s = sc.transform(z_fit)
            zq_s = sc.transform(z_q)
            k_eff = min(self.k, len(z_fit))
            neighbors = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", n_jobs=2).fit(zf_s)
            dists, idx = neighbors.kneighbors(zq_s)
            w = 1.0 / (dists + self.dist_smooth)
            w_sum = np.sum(w, axis=1, keepdims=True)
            w_norm = w / np.maximum(w_sum, 1e-12)
            r_nbr = r_fit[idx]
            mean_r = np.sum(w_norm * r_nbr, axis=1)
            disp_r = np.sqrt(np.sum(w_norm * (r_nbr - mean_r[:, None]) ** 2, axis=1))
            return mean_r, disp_r

        for itr, iva in grouped_folds(groups, 0, n_folds=n_folds):
            mr, dr = _fit_query(Z_tr[itr], resid_rate[itr], Z_tr[iva])
            out_tr.iloc[iva, 0] = mr
            out_tr.iloc[iva, 1] = dr

        mr_va, dr_va = _fit_query(Z_tr, resid_rate, Z_va)
        out_va = pd.DataFrame({"OOF_KNN_RESID_K45": mr_va, "OOF_KNN_LOCAL_DISP_K45": dr_va}, index=X_raw_va.index)
        return out_tr, out_va


def v34_air_trans_features(df_raw: pd.DataFrame, include_cat: bool = True) -> pd.DataFrame:
    """Verified Wave 4B air-distance & destination-transport interaction features (RawTW -0.84 EUR r100, SVR -0.12 EUR)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    pais = df["PAISDEST"].astype(str)
    trans = df["TRANSPRIN"].astype(str)
    is_dom = (pais == "España").to_numpy(float)
    is_air = trans.str.contains("aéreo|Avión", case=False, na=False).to_numpy(float)
    dkm = np.nan_to_num(dist_km(df_raw), nan=0.0)
    out = pd.DataFrame({
        "AIR_X_LOGDIST_DOM": is_air * is_dom * np.log1p(dkm),
        "AIR_X_ABROAD": is_air * (1.0 - is_dom),
    }, index=df_raw.index)
    if include_cat:
        out["PAIS_X_TRANSPRIN"] = (pais + "|" + trans).astype(object)
    return out


def v34_gasto_pago_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Verified Wave 4B spending-breadth & employer-payer duration features for SVR (-0.094 EUR 10f / -0.144 EUR r100)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sqrt_n = np.sqrt(n + 5.0)
    gasto_cols = [c for c in df.columns if c.startswith("GASTO_")]
    n_gasto = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in gasto_cols)
    pago_emp = (
        df["PAGO_ALOJA"].astype(str).str.contains("empresa|otro", case=False, na=False)
        | df["PAGO_TRANS"].astype(str).str.contains("empresa|otro", case=False, na=False)
        | df["PAGO_MANUT"].astype(str).str.contains("empresa|otro", case=False, na=False)
    ).to_numpy(float)
    return pd.DataFrame({
        "N_GASTO_X_SQRTN": n_gasto * sqrt_n,
        "PAGO_EMPRESA_ANY": pago_emp,
        "PAGO_EMP_X_SQRTN": pago_emp * sqrt_n,
    }, index=df_raw.index)


def v35_prior_sharing_matrix(df_raw: pd.DataFrame) -> np.ndarray:
    """Five verified Wave 5 linear cost-sharing & Out-EU nature physics terms (-1.54 EUR on CleanNightlyRidgePrior)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sn = np.sqrt(n + 5.0)
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    paid = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy(float)
    hijos = (df["VIAJA_HIJOS"].astype(str) == "Sí").to_numpy(float)
    amigos = (df["VIAJA_AMIGOS"].astype(str) == "Sí").to_numpy(float)
    outeu = (~df["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy(float)
    nat = (df["MOTIV"].astype(str) == "Turismo de naturaleza").to_numpy(float)
    return np.column_stack([
        (1.0 / miem) * paid * sn / 4.0,
        ((miem == 1.0) * paid * (np.maximum(n - 6.0, 0.0) ** 0.75)) / 5.0,
        ((miem == 1.0) & (hijos > 0.5)).astype(float) * sn / 4.0,
        (amigos * paid * sn) / 4.0,
        (outeu * nat * sn) / 4.0,
    ])


def v36_prior_sharing_matrix(df_raw: pd.DataFrame) -> np.ndarray:
    """Five verified Wave 6 linear per-person cost-splitting terms (-0.473 EUR 10f / -0.593 EUR r100 on CleanNightlyRidgePrior)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sn = np.sqrt(n + 5.0)
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    mh = np.maximum(pd.to_numeric(df["MH"], errors="coerce").fillna(2.0).to_numpy(float), 1.0)
    edad = pd.to_numeric(df["EDAD"], errors="coerce").fillna(45.0).to_numpy(float)
    paid = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy(float)
    trans = df["TRANSPRIN"].astype(str)
    is_car = (trans.str.startswith("Automóvil") | trans.str.contains("alquilados", regex=False)).to_numpy(float)
    is_air = trans.str.contains("aéreo|Avión", case=False, na=False).to_numpy(float)
    g_al = (df["GASTO_ALOJA"].astype(str) == "Sí").to_numpy(float)
    g_bar = (df["GASTO_BAREST"].astype(str) == "Sí").to_numpy(float)
    g_act = (df["GASTO_ACT"].astype(str) == "Sí").to_numpy(float)
    amigos = (df["VIAJA_AMIGOS"].astype(str) == "Sí").to_numpy(float)
    solo = (df["VIAJA_SOLO"].astype(str) == "Sí").to_numpy(float)
    return np.column_stack([
        (g_al * paid + 0.5 * is_car) * (1.0 / miem) * sn / 4.0,
        (is_air + 0.5 * g_bar + 0.5 * g_act) * sn / 4.0,
        ((amigos > 0.5) & (edad <= 35.0)).astype(float) * paid * sn / 4.0,
        ((miem == 1.0) & (solo < 0.5) & (edad >= 50.0)).astype(float) * paid * sn / 4.0,
        (miem < mh).astype(float) * paid * sn / 4.0,
    ])


def v36_payer_sharing_matrix(df_raw: pd.DataFrame) -> np.ndarray:
    """Three verified Wave 6 multiplicative cost-splitting terms (-1.241 EUR 10f / -1.083 EUR r100 on PayerTweedie 1.35)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    edad = pd.to_numeric(df["EDAD"], errors="coerce").fillna(45.0).to_numpy(float)
    paid = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy(float)
    trans = df["TRANSPRIN"].astype(str)
    is_car = (trans.str.startswith("Automóvil") | trans.str.contains("alquilados", regex=False)).to_numpy(float)
    g_al = (df["GASTO_ALOJA"].astype(str) == "Sí").to_numpy(float)
    hijos = (df["VIAJA_HIJOS"].astype(str) == "Sí").to_numpy(float)
    solo = (df["VIAJA_SOLO"].astype(str) == "Sí").to_numpy(float)
    return np.column_stack([
        ((miem == 1.0) & (hijos > 0.5)).astype(float),
        ((miem == 1.0) & (solo < 0.5) & (edad >= 50.0)).astype(float) * paid,
        (g_al * paid + 0.5 * is_car) * (1.0 / miem),
    ])


def v37_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Map raw survey predictors to row-aligned Ridge and Tweedie terms without fitting on other trips."""
    return _trip_cost_terms(clean_frame(df_raw, apply_clean=True))


def _trip_cost_terms(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = df["NPERNOC"].to_numpy(float)
    sn = duration_scale(df) / 4.0
    nights = np.minimum(n, 60.0) / 10.0
    members = df["MIEMV"].to_numpy(float)
    partial = members < df["MH"].to_numpy(float)
    # One extra companion is a lower bound when the survey reports non-household travellers.
    company = df[["VIAJA_AMIGOS", "VIAJA_OTROSFAMILIARES", "VIAJA_COMPTRABAJO"]].eq("Sí").any(axis=1)
    party = members + (company.to_numpy() | ((members == 1) & df["VIAJA_SOLO"].ne("Sí").to_numpy()))
    market = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy()
    rental = df["ALOJAPRIN"].str.startswith("Vivienda completa").to_numpy() * partial * sn
    income = np.log(df["INGR_HOG"].map(INGR_EUR_MAP).fillna(3000).to_numpy(float) / 3000.0) * sn
    high = df["INGR_HOG"].eq("5000 euros o más").to_numpy() * sn
    beach = high * df["MOTIV"].eq("Turismo de sol y playa").to_numpy()
    senior = df["PAISDEST"].ne("España").to_numpy() * sn * np.clip((df["EDAD"].to_numpy(float) - 45) / 20, 0, 1)
    car = df["TRANSPRIN"].str.startswith("Automóvil").to_numpy()
    paid_car = car & df["GASTO_TRANS"].eq("Sí").to_numpy()
    air = df["TRANSPRIN"].eq("Transporte aéreo").to_numpy() * sn
    durable = df["GASTO_BIENDUR"].eq("Sí").to_numpy() / members
    meals = df["GASTO_BAREST"].eq("Sí").to_numpy() * nights
    other = df["GASTO_RESTO"].eq("Sí").to_numpy() * nights
    ridge = np.column_stack([
        income * market, beach, paid_car * np.nan_to_num(dist_km(df)) / 400.0, rental,
        np.log1p(n) / (2 * party), senior, durable, sn * df["FIDELIDAD_DEST"].eq("No informado").to_numpy() * market,
        air * df["ALOJAPRIN"].str.startswith("Viviendas de fam").to_numpy(), air * df["PAISNAC"].ne("España").to_numpy(),
    ])
    payer = np.column_stack([
        income, income * market, high * market, beach, senior, meals, other,
        df["GASTO_ACT"].eq("Sí").to_numpy() * nights, meals * market, other * market, rental,
        paid_car * sn / party, paid_car * sn, car * sn * partial, durable, durable * sn,
    ])
    return ridge, payer


def v38_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extend both v37 matrices with itinerary costs observable for a new trip, in input order."""
    return _itinerary_terms(clean_frame(df_raw, apply_clean=True))


def _itinerary_terms(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ridge, payer = _trip_cost_terms(df)
    sn = duration_scale(df) / 4.0
    members = df["MIEMV"].to_numpy(float)
    abroad = df["PAISDEST"].ne("España").to_numpy()
    market = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy()
    air = df["TRANSPRIN"].eq("Transporte aéreo").to_numpy()
    at_sea = (df["TRANSPRIN"].str.startswith("Embarcación") | df["TRANSPRIN"].eq("Crucero")
              | df["ALOJAPRIN"].eq("Crucero")).to_numpy()
    sea_nights = at_sea * np.minimum(df["NPERNOC"].to_numpy(float), 60) / 10
    age = df["EDAD"].to_numpy(float)
    older, younger = np.clip((age - 45) / 20, 0, 1), np.clip((40 - age) / 20, 0, 1)
    # Unknown advance booking has a neutral log effect at 30 days.
    lead = np.log((df["ANT_PAQ"].map(ANT_DAYS_MAP).fillna(30).to_numpy() + 1) / 31) / 2
    offline = df["RESERV_PAQ"].eq("En una agencia de viajes o touroperador presencialmente, por mail o por teléfono")
    companions = df[["VIAJA_HIJOS", "VIAJA_PAREJA"]].eq("Sí").to_numpy()
    activities = ["ACTI_RELAX", "ACTI_GASTRO", "ACTI_VISITASCULTU", "ACTI_NAVEGA",
                  "ACTI_COMPRAS", "ACTI_ESPECULTU", "ACTI_TEMATICOS"]
    count = df[activities].eq("Sí").sum(axis=1).to_numpy() * sn
    package = df["PAQUETE"].eq("Sí").to_numpy() * sn
    extras = df[["GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST", "GASTO_ACT"]].eq("Sí").to_numpy()
    nature = df["MOTIV"].eq("Turismo de naturaleza").to_numpy() * sn
    return np.column_stack([
        ridge, lead * sn, offline.to_numpy() * sn, lead * abroad * sn, older * air * sn, older * abroad * market * sn,
        younger * air * sn, younger * abroad * sn, air / members, air[:, None] * companions,
        air * df["VIAJA_SOLO"].ne("Sí").to_numpy() * (members == 1), sea_nights,
    ]), np.column_stack([
        payer, count, count * abroad, count * air, package[:, None] * extras, nature * air,
        nature * abroad, nature * abroad * market, sea_nights,
    ])


def v40_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return row-aligned Ridge and payer inputs for trips with survey booking and household fields."""
    return _booking_terms(clean_frame(df_raw, apply_clean=True))


def _booking_terms(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ridge, payer = _itinerary_terms(df)
    sn = duration_scale(df) / 4.0
    air = df["TRANSPRIN"].eq("Transporte aéreo").to_numpy()
    abroad = df["PAISDEST"].ne("España").to_numpy()
    market = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy()
    rental = df["ALOJAPRIN"].str.startswith("Vivienda completa").to_numpy()
    members, home = df["MIEMV"].to_numpy(float), df["MH"].to_numpy(float)
    income = df["INGR_HOG"].map(INGR_EUR_MAP).fillna(3000).to_numpy(float)
    log_income = np.log(income / 3000.0)
    high = income >= 5000
    boating = df["ACTI_NAVEGA"].eq("Sí").to_numpy() & high
    # Missing timings activate neither 31–90 day indicator.
    booking = df[["ANT_TRANSP", "ANT_ALOJA"]].eq("de 31 a 90 días").to_numpy()
    shared = np.column_stack([abroad & booking[:, 0], air & booking[:, 1], boating & air, boating & market]) * sn[:, None]
    rents = np.column_stack([
        rental * (income >= 4000), rental * log_income, rental * high, rental * log_income * (members < home),
    ]) * sn[:, None]
    budget = np.column_stack([np.log(members), np.log(home)]) * log_income[:, None] * sn[:, None]
    return np.column_stack([ridge, shared, rents]), np.column_stack([payer, shared, budget])


def v42_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Append row-local timing and cost-sharing terms to both v40 designs for overnight trips."""
    df = clean_frame(df_raw, apply_clean=True)
    ridge, payer = _booking_terms(df)
    n = df["NPERNOC"].to_numpy(float)
    scale = duration_scale(df)[:, None] / 4.0
    away = df["PAISDEST"].ne("España").to_numpy()
    air = df["TRANSPRIN"].eq("Transporte aéreo").to_numpy()
    visiting = df["MOTIV"].str.startswith("Visitas").to_numpy()
    other = ~visiting & df["TIPOVIAJ"].ne("Trabajo").to_numpy()
    # A smooth 10-night term gives similar stays similar weights (about 0.6 at 7 and 15 nights).
    mid = np.exp(-0.5 * (np.log(n / 10) / 0.38) ** 2)
    timing = np.column_stack([mid * away * other, mid * away * visiting, mid * air])
    weeks = np.column_stack([np.clip((n - 7) / 7, 0, 1), np.clip((n - 14) / 14, 0, 1), mid]) * away[:, None]

    members = df["MIEMV"].to_numpy(float)
    partial = members < df["MH"].to_numpy(float)
    company = (members == 1) & df["VIAJA_SOLO"].ne("Sí").to_numpy()
    low = df["LOW_COST"].eq("Sí").to_numpy()
    fares = np.column_stack([low * company, low * partial, low * np.log(members)])
    couple = df["TIPHOGAR"].str.startswith("Pareja con hijos").to_numpy() & away
    partner = df["VIAJA_PAREJA"].eq("Sí").to_numpy()
    children = df["VIAJA_HIJOS"].eq("Sí").to_numpy()
    family = np.column_stack([couple * partner, couple * ~children, couple * partial])
    return (np.column_stack([ridge, timing * scale, fares * scale]),
            np.column_stack([payer, weeks * scale, fares * scale, family * scale]))


def v45_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """For overnight survey trips, append work, short-break and hiking terms in the original row order."""
    ridge, payer = v42_trip_cost_matrices(df_raw)
    n = df_raw["NPERNOC"].to_numpy(float)
    scale = duration_scale(df_raw)[:, None] / 4.0
    log_days = np.log((n + 1) / 7)
    abroad = df_raw["PAISDEST"].ne("España").to_numpy()
    market = ~df_raw["ALOJAPRIN"].isin(NON_MARKET_LODGING).to_numpy()
    air = df_raw["TRANSPRIN"].eq("Transporte aéreo").to_numpy()
    employed = df_raw["RELAECON"].eq("Ocupado").to_numpy()
    hike = df_raw["ACTI_SENDER"].eq("Sí").to_numpy()
    short = n <= 3
    couple = short & df_raw["VIAJA_PAREJA"].eq("Sí").to_numpy()
    work = np.column_stack([employed & abroad, employed * abroad * log_days, employed * market * log_days])
    outdoors = np.column_stack([hike & abroad, hike * log_days, hike & air])
    return (
        np.column_stack([ridge, work * scale, np.column_stack([couple, couple & market]) * scale]),
        np.column_stack([payer, outdoors * scale, np.column_stack([couple, short & abroad, short & air]) * scale]),
    )


class TripCostRidgePrior(CleanNightlyRidgePrior):
    """Add shared transport, rental and disposable-income effects to the trip baseline."""

    matrices = staticmethod(v37_trip_cost_matrices)

    def _design(self, df_raw, fixed, nightly):
        ridge, _ = self.matrices(df_raw)
        return hstack([super()._design(df_raw, fixed, nightly), csr_matrix(ridge)], format="csr")


class TripCostPayerPrior(PayerPoissonPrior):
    """Downweight long stays relative to v36 and omit sparse booking and payer indicators."""

    WEIGHT_POWER = 1
    matrices = staticmethod(v37_trip_cost_matrices)

    def _categories(self, X_raw):
        return super()._categories(X_raw).drop(columns=[
            "PAQ_ACT", "PPAL_ALOJA_PAQ", "PPAL_TRANSP_PAQ", "PAQ_ALOJA", "PAQ_COMBEB", "PAQ_TRANSP", "GASTO_PAQ",
            "RESERV_TRANSP", "RESERV_PAQ", "RESERV_ALOJA", "booking_channel", "route_booking",
            "PAGO_ALOJA", "PAGO_MANUT", "PAGO_TRANS", "route_payer", "PAISNAC", "NACION", "PAISNACIO",
        ])

    def _design(self, df_raw, cats):
        _, payer = self.matrices(df_raw)
        return hstack([super()._design(df_raw, cats), csr_matrix(payer)], format="csr")


class ItineraryRidgePrior(TripCostRidgePrior):
    matrices = staticmethod(v38_trip_cost_matrices)


class ItineraryPayerPrior(TripCostPayerPrior):
    matrices = staticmethod(v38_trip_cost_matrices)


class BookingRidgePrior(TripCostRidgePrior):
    matrices = staticmethod(v40_trip_cost_matrices)


class BookingPayerPrior(TripCostPayerPrior):
    matrices = staticmethod(v40_trip_cost_matrices)


class DurationRidgePrior(TripCostRidgePrior):
    matrices = staticmethod(v42_trip_cost_matrices)


class DurationPayerPrior(TripCostPayerPrior):
    matrices = staticmethod(v42_trip_cost_matrices)


class ActivityRidgePrior(TripCostRidgePrior):
    matrices = staticmethod(v45_trip_cost_matrices)


class ActivityPayerPrior(TripCostPayerPrior):
    matrices = staticmethod(v45_trip_cost_matrices)


def v46_trip_cost_matrices(df_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return row-aligned costs for overnight trips, separating companions from household type."""
    ridge, payer = v45_trip_cost_matrices(df_raw)
    europe = df_raw["PAISDEST"].eq("Resto de Europa").to_numpy()
    distant = ~df_raw["PAISDEST"].isin(["España", "Resto de Europa"]).to_numpy()
    partner = df_raw["VIAJA_PAREJA"].eq("Sí").to_numpy()
    single_parent = df_raw["TIPHOGAR"].str.startswith("Padre o madre sólo", na=False).to_numpy()
    party = np.column_stack([partner & europe, partner & distant, single_parent & europe, single_parent & distant])
    party = party * duration_scale(df_raw)[:, None] / 4.0
    # Scaling by a factor k divides the effective L2 penalty for that block by k squared.
    return np.column_stack([2.0 * ridge, party]), np.column_stack([1.5 * payer, party])


class RegionalRidgePrior(TripCostRidgePrior):
    """Pool sparse province and star-by-destination categories in the additive cost estimate."""

    matrices = staticmethod(v46_trip_cost_matrices)
    SHARING_SCALE = 2.0
    FIXED_ABROAD_EFFECTS = False

    def _fixed_nightly_cats(self, df_raw):
        fixed, nightly = super()._fixed_nightly_cats(df_raw)
        return fixed.drop(columns="PROVDEST_DOM"), nightly.drop(columns=["PROVDEST_DOM", "STARS_PAIS"])


class RegionalPayerPrior(TripCostPayerPrior):
    """Shrink geographic levels more strongly than duration and sharing terms."""

    matrices = staticmethod(v46_trip_cost_matrices)
    SHARING_SCALE = 1.5

    def _category_terms(self, cats, dur):
        fixed, slopes = super()._category_terms(cats, dur)
        names = self.fixed_enc.get_feature_names_out()
        geography = [name.startswith(("CCAADEST_", "PROVDEST_", "CCAA_RESIDENCIA_")) for name in names]
        return fixed.multiply(np.where(geography, 0.4, 1.0)), slopes * 1.5


def hotel_trip_cost_matrices(trips: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Append three domestic hotel price signals to the two regional designs in trip order."""
    ridge, payer = v46_trip_cost_matrices(trips)
    members = trips.MIEMV.to_numpy(float)
    party = members + ((members == 1) & trips.VIAJA_SOLO.eq("No").to_numpy())
    domestic = trips.PAISDEST.eq("España").to_numpy()
    local = trips.PROVDEST.map(INE_PROV_ADR_AUG25)
    if not (party > 0).all() or local[domestic].isna().any():
        raise ValueError("Invalid party size or unknown domestic province")

    # Approximate one room per two travellers. No actual room count is available.
    share = np.ceil(party / 2) / party
    paid = trips.GASTO_ALOJA.eq("Sí").to_numpy()
    hotel = paid & trips.ALOJAPRIN.str.startswith("Hotel").to_numpy()
    exposure = domestic * hotel * np.sqrt(trips.NPERNOC.to_numpy(float) / 5)
    stars = pd.to_numeric(trips.NESTR_PPAL.str[0], errors="coerce").map(INE_STAR_ADR_AUG25)
    avg = INE_NATIONAL_ADR_AUG25
    region = local.fillna(avg).to_numpy() / avg
    category = stars.fillna(avg).to_numpy() / avg
    tariff = np.column_stack([exposure * (region - 1), exposure * (category - 1),
                              exposure * share * (region * category - 1)])
    if not np.isfinite(tariff).all():
        raise ValueError("Invalid hotel signals")
    return np.column_stack([ridge, 2 * tariff]), np.column_stack([payer, 1.5 * tariff])


class HotelRidgePrior(RegionalRidgePrior):
    matrices = staticmethod(hotel_trip_cost_matrices)


class HotelPayerPrior(RegionalPayerPrior):
    matrices = staticmethod(hotel_trip_cost_matrices)


def v35_sharing_features(
    df_raw: pd.DataFrame,
    cols: tuple[str, ...] | None = None,
    validate: bool = False,
) -> pd.DataFrame:
    """Verified Wave 5 per-person cost-sharing & Out-EU expedition features (SVR -1.00 EUR, RawTW -0.68 EUR)."""
    df = clean_frame(df_raw, apply_clean=False, native_na_applicable=True)
    n = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    sn = np.sqrt(n + 5.0)
    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    paid = (~df["ALOJAPRIN"].isin(NON_MARKET_LODGING)).to_numpy(float)
    hijos = (df["VIAJA_HIJOS"].astype(str) == "Sí").to_numpy(float)
    outeu = (~df["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy(float)
    nat = (df["MOTIV"].astype(str) == "Turismo de naturaleza").to_numpy(float)
    full = pd.DataFrame({
        "SOLO_PAID_LONG": (miem == 1.0).astype(float) * paid * (np.maximum(n - 6.0, 0.0) ** 0.75),
        "MIEMV1_HIJOS_SQRTN": ((miem == 1.0) & (hijos > 0.5)).astype(float) * sn,
        "OUTEU_NATURE_SQRTN": outeu * nat * sn,
    }, index=df_raw.index)
    out = full[list(cols)] if cols is not None else full
    if validate:
        for c in out.columns:
            v = out[c].to_numpy(float)
            assert not np.isinf(v).any() and len(np.unique(v[np.isfinite(v)])) > 1, f"Invalid v35 feature: {c}"
    return out


def crossfit_prior(
    prior_cls,
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_raw_va: pd.DataFrame,
    n_folds: int = 5,
    **kwargs,
):
    """Strictly grouped inner-OOF prior on X_raw_tr + full-train fit predicting X_raw_va."""
    groups = make_groups(X_raw_tr)
    oof_tr = np.empty(len(X_raw_tr), dtype=float)
    for itr, iva in grouped_folds(groups, 0, n_folds=n_folds):
        m = prior_cls(**kwargs).fit(X_raw_tr.iloc[itr], y_tr[itr])
        oof_tr[iva] = m.predict(X_raw_tr.iloc[iva])
    full_model = prior_cls(**kwargs).fit(X_raw_tr, y_tr)
    pred_va = full_model.predict(X_raw_va)
    return oof_tr, pred_va, full_model
