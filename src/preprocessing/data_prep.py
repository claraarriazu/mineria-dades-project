"""Clean survey responses following notebooks/01_eda_limpieza.Rmd."""

import re

import numpy as np
import pandas as pd

from src.config import NON_MARKET_LODGING
from src.evaluation.validation import make_groups

OWN_CAR = "Automóvil u otros vehículos particulares propios o cedidos"
COMMUTE = "Desplazamiento al centro de trabajo"

SOURCE_TYPOS = {
    "Autubús": "Autobús",
    "travñes": "través",
    "presencialemente": "presencialmente",
    "presencialemnte": "presencialmente",
}

ORDINAL_MAPS = {
    "INGR_HOG": {
        "Hasta 999 euros": 1.0,
        "De 1000 a 1499 euros": 2.0,
        "De 1500 a 2499 euros": 3.0,
        "De 2500 a 3499 euros": 4.0,
        "De 3500 a 4999 euros": 5.0,
        "5000 euros o más": 6.0,
    },
    "NIVELEST": {
        "Educación primaria o inferior": 1.0,
        "Educación secundaria, primera etapa": 2.0,
        "Educación secundaria, segunda etapa": 3.0,
        "Educación superior": 4.0,
    },
    "TAMAMU": {
        "Menos de 10.000 habitantes": 1.0,
        "De 10.000 a 19.999 habitantes": 2.0,
        "De 20.000 a 49.999 habitantes": 3.0,
        "De 50.000 a 99.999 habitantes": 4.0,
        "100.000 o más habitantes": 5.0,
    },
    "URBA": {
        "Zona escasamente poblada": 1.0,
        "Zona media": 2.0,
        "Zona muy poblada": 3.0,
    },
    "NESTR_PPAL": {
        "1 estrella": 1.0,
        "2 estrellas": 2.0,
        "3 estrellas": 3.0,
        "4 estrellas": 4.0,
        "5 estrellas": 5.0,
    },
    "ANT_ALOJA": {
        "En el mismo día": 1.0,
        "de 2 a 7 días": 2.0,
        "de 8 a 15 días": 3.0,
        "de 16 a 30 días": 4.0,
        "de 31 a 90 días": 5.0,
        "Más de 3 meses": 6.0,
    },
    "ANT_TRANSP": {
        "En el mismo día": 1.0,
        "de 2 a 7 días": 2.0,
        "de 8 a 15 días": 3.0,
        "de 16 a 30 días": 4.0,
        "de 31 a 90 días": 5.0,
        "Más de 3 meses": 6.0,
    },
    "ANT_PAQ": {
        "En el mismo día": 1.0,
        "de 2 a 7 días": 2.0,
        "de 8 a 15 días": 3.0,
        "de 16 a 30 días": 4.0,
        "de 31 a 90 días": 5.0,
        "Más de 3 meses": 6.0,
    },
}


def _normalize_text(series: pd.Series) -> pd.Series:
    """Normalize whitespace and fix source typos by mapping unique string values."""
    uniq = series.dropna().unique()
    mapping = {}
    for val in uniq:
        s = re.sub(r"\s+", " ", str(val).strip())
        for wrong, right in SOURCE_TYPOS.items():
            if wrong in s:
                s = s.replace(wrong, right)
        mapping[val] = s
    # Mapping an empty dictionary converts an entirely skipped question to float.
    return series.map(mapping) if mapping else series


def clean_frame(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    """Clean raw predictors using row-wise EDA rules (zero train/test leakage).

    Always drops constant/redundant columns (ANYO, MES, DESTESP) and normalizes
    whitespace/source typos so ordinal maps (e.g. TAMAMU) never turn into NaNs.
    When ``native_na_applicable=True`` (for LightGBM/XGBoost), structural 'No aplicable'
    skips stay as native NaN while genuinely missing responses become 'No informado'.
    """
    df = df_raw.copy()

    # 1. Drop constant and 1-to-1 redundant columns
    drop_cols = [c for c in ("ANYO", "MES", "DESTESP") if c in df.columns]
    df = df.drop(columns=drop_cols)

    # 2. Always normalize whitespace and source typos across string columns
    obj_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "str"]
    for c in obj_cols:
        df[c] = _normalize_text(df[c])

    # 3. Categorical integer code
    if "CCAA_RESIDENCIA" in df.columns:
        df["CCAA_RESIDENCIA"] = df["CCAA_RESIDENCIA"].astype(int).astype(str)

    if not apply_clean and not native_na_applicable:
        return df

    # 4. Compute all 14 questionnaire skip-logic masks BEFORE mutating values
    sin_paquete = df["PAQUETE"].isin(["No", "No sabe"]) | (df["TIPOVIAJ"] == COMMUTE)
    viaja_cols = [c for c in df.columns if c.startswith("VIAJA_")]
    acti_cols = [c for c in df.columns if c.startswith("ACTI_")]

    rules = [
        (["LOW_COST"], df["TRANSPRIN"] != "Transporte aéreo"),
        (["AVE"], df["TRANSPRIN"] != "Tren"),
        (["NESTR_PPAL"], df["ALOJAPRIN"] != "Hotel o apartahotel"),
        (["SITPROF"], df["RELAECON"].isin(["Jubilado", "Parado", "Resto inactivos"])),
        (viaja_cols + ["PAQUETE", "GASTO_PAQ"], df["TIPOVIAJ"] == COMMUTE),
        (acti_cols, df["TIPOVIAJ"] == COMMUTE),
        (
            ["PAQ_TRANSP", "PAQ_ALOJA", "PAQ_COMBEB", "PAQ_ACT", "ANT_PAQ", "RESERV_PAQ"],
            sin_paquete,
        ),
        (["PPAL_TRANSP_PAQ"], sin_paquete | df["PAQ_TRANSP"].eq("No")),
        (["PPAL_ALOJA_PAQ"], sin_paquete | df["PAQ_ALOJA"].eq("No")),
        (["PAGO_TRANS", "PAGO_MANUT"], ~df["TIPOVIAJ"].isin(["Trabajo", COMMUTE])),
        (["PAGO_ALOJA"], ~df["TIPOVIAJ"].isin(["Trabajo", COMMUTE]) | df["ALOJAPRIN"].isin(NON_MARKET_LODGING)),
        (
            ["ANT_ALOJA", "RESERV_ALOJA"],
            df["ALOJAPRIN"].isin(NON_MARKET_LODGING | {"Crucero"})
            | df["PAQ_ALOJA"].eq("Sí")
            | (df["TIPOVIAJ"] == COMMUTE),
        ),
        (
            ["ANT_TRANSP", "RESERV_TRANSP"],
            df["TRANSPRIN"].isin({OWN_CAR, "Crucero"})
            | df["PAQ_TRANSP"].eq("Sí")
            | (df["TIPOVIAJ"] == COMMUTE),
        ),
        (["FIDELIDAD_DEST"], df["TIPOVIAJ"].isin([COMMUTE, "Estudio"])),
    ]

    if native_na_applicable:
        na_masks = {c: pd.Series(False, index=df.index) for c in obj_cols}
        for cols, mask in rules:
            for c in cols:
                if c in na_masks:
                    na_masks[c] = na_masks[c] | (df[c].isna() & mask)
        for c in obj_cols:
            is_unreported = df[c].isna() & (~na_masks[c])
            if is_unreported.any():
                df[c] = df[c].where(~is_unreported, "No informado")
        return df

    for cols, mask in rules:
        for c in cols:
            if c in df.columns:
                df[c] = df[c].where(~(df[c].isna() & mask), "No aplicable")

    # 5. Remaining categorical NAs are genuinely unreported ("No informado")
    for c in obj_cols:
        df[c] = df[c].fillna("No informado")

    return df


def duplicate_sample_weights(X_raw_tr: pd.DataFrame, mode: str = "none") -> np.ndarray:
    """Training-only sample weights downweighting exact-predictor duplicate groups."""
    n = len(X_raw_tr)
    if mode == "none":
        return np.ones(n, dtype=float)
    groups = make_groups(X_raw_tr)
    counts = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy(dtype=float)
    if mode == "inv_sqrt":
        w = 1.0 / np.sqrt(counts)
    elif mode == "inv":
        w = 1.0 / counts
    else:
        raise ValueError(f"Unknown duplicate weight mode: {mode}")
    return w / w.mean()


def train_outlier_weights(X_raw_tr: pd.DataFrame, y_tr: np.ndarray, mode: str = "none") -> np.ndarray:
    """Optional soft downweighting of extreme multivariate training anomalies (never touches val/test)."""
    n = len(X_raw_tr)
    if mode == "none":
        return np.ones(n, dtype=float)
    if mode == "soft_downweight":
        # Flag only severe low-spend long-stay domestic anomalies (rate < 35 EUR/sqrt-night and NPERNOC >= 35)
        rate = y_tr / np.sqrt(X_raw_tr["NPERNOC"].to_numpy(float) + 5.0)
        is_dom = (X_raw_tr["PAISDEST"] == "España").to_numpy()
        long_stay = (X_raw_tr["NPERNOC"] >= 35).to_numpy()
        anom = is_dom & long_stay & (rate < 35.0)
        w = np.where(anom, 0.25, 1.0)
        return w / w.mean()
    raise ValueError(f"Unknown outlier weight mode: {mode}")
