"""Ordinal survey features shared by the tree models."""

import numpy as np
import pandas as pd


ANT_MAP = {
    "En el mismo día": 0.5,
    "de 2 a 7 días": 4.5,
    "de 8 a 15 días": 11.5,
    "de 16 a 30 días": 23.0,
    "de 31 a 90 días": 60.0,
    "Más de 3 meses": 120.0,
}
TAMAMU_MAP = {
    "Menos de 10.000 habitantes": 1.0,
    "De 10.000 a 19.999 habitantes": 2.0,
    "De 20.000 a 49.999 habitantes": 3.0,
    "De 50.000 a 99.999 habitantes": 4.0,
    "100.000  o más habitantes": 5.0,
}
URBA_MAP = {
    "Zona escasamente poblada": 1.0,
    "Zona media": 2.0,
    "Zona muy poblada": 3.0,
}
NIVELEST_MAP = {
    "Educación primaria o inferior": 1.0,
    "Educación secundaria, primera etapa": 2.0,
    "Educación secundaria, segunda etapa": 3.0,
    "Educación superior": 4.0,
}


def ordinal_features(df):
    """Exact ordinal numeric encodings recommended in docs/data-notes.md."""
    out = pd.DataFrame(index=df.index)
    for c in ("ANT_ALOJA", "ANT_TRANSP", "ANT_PAQ"):
        days = df[c].map(ANT_MAP).fillna(0.0).to_numpy(float)
        out[f"{c}_LOGDAYS"] = np.log1p(days)
    out["ANT_MAX_LOGDAYS"] = np.maximum.reduce([
        out["ANT_ALOJA_LOGDAYS"].to_numpy(),
        out["ANT_TRANSP_LOGDAYS"].to_numpy(),
        out["ANT_PAQ_LOGDAYS"].to_numpy(),
    ])
    out["TAMAMU_ORD"] = df["TAMAMU"].map(TAMAMU_MAP).fillna(3.0).to_numpy(float)
    out["URBA_ORD"] = df["URBA"].map(URBA_MAP).fillna(2.0).to_numpy(float)
    out["NIVELEST_ORD"] = df["NIVELEST"].map(NIVELEST_MAP).fillna(3.0).to_numpy(float)
    out["FIDELIDAD_NUM"] = (df["FIDELIDAD_DEST"] == "Sí").astype(float) - (df["FIDELIDAD_DEST"] == "No").astype(float)
    n_acti = sum((df[c] == "Sí").to_numpy(float) for c in df.columns if c.startswith("ACTI_"))
    out["N_ACTI_PER_DAY"] = n_acti / (df["NPERNOC"].to_numpy(float) + 1.0)
    return out
