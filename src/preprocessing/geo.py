"""Objective Spanish geography lookups (Competition Rule 7)."""

import numpy as np
import pandas as pd

PROV_XY = {
    "Albacete": (38.99, -1.86), "Alicante/Alacant": (38.35, -0.48),
    "Almería": (36.84, -2.46), "Asturias": (43.36, -5.85),
    "Badajoz": (38.88, -6.97), "Balears (Illes)": (39.57, 2.65),
    "Barcelona": (41.39, 2.17), "Burgos": (42.34, -3.70),
    "Cantabria": (43.46, -3.80), "Castellón/Castelló": (39.99, -0.05),
    "Ceuta": (35.89, -5.32), "Ciudad Real": (38.99, -3.93),
    "Coruña (A)": (43.36, -8.41), "Cuenca": (40.07, -2.13),
    "Cáceres": (39.47, -6.37), "Cádiz": (36.53, -6.29),
    "Córdoba": (37.88, -4.78), "Girona": (41.98, 2.82),
    "Granada": (37.18, -3.60), "Guadalajara": (40.63, -3.16),
    "Guipúzcoa": (43.32, -1.98), "Huelva": (37.26, -6.95),
    "Huesca": (42.14, -0.41), "Jaén": (37.77, -3.79),
    "León": (42.60, -5.57), "Lleida": (41.62, 0.62),
    "Lugo": (43.01, -7.56), "Madrid": (40.42, -3.70),
    "Melilla": (35.29, -2.94), "Murcia": (37.99, -1.13),
    "Málaga": (36.72, -4.42), "Navarra": (42.81, -1.64),
    "Ourense": (42.34, -7.86), "Palencia": (42.01, -4.53),
    "Palmas (Las)": (28.12, -15.43), "Pontevedra": (42.43, -8.64),
    "Rioja (La)": (42.47, -2.45), "Salamanca": (40.97, -5.66),
    "Santa Cruz de Tenerife": (28.47, -16.25), "Segovia": (40.95, -4.12),
    "Sevilla": (37.39, -5.98), "Soria": (41.76, -2.46),
    "Tarragona": (41.12, 1.25), "Teruel": (40.34, -1.11),
    "Toledo": (39.86, -4.02), "Valencia/València": (39.47, -0.38),
    "Valladolid": (41.65, -4.72), "Vizcaya": (43.26, -2.93),
    "Zamora": (41.50, -5.75), "Zaragoza": (41.65, -0.89),
    "Álava": (42.85, -2.67), "Ávila": (40.66, -4.70),
}

CCAA_XY = {
    1: (37.3, -4.9), 2: (41.65, -0.89), 3: (43.36, -5.85), 4: (39.57, 2.65),
    5: (28.3, -15.8), 6: (43.46, -3.80), 7: (41.65, -4.72), 8: (39.86, -4.02),
    9: (41.39, 2.17), 10: (39.47, -0.38), 11: (38.92, -6.34), 12: (42.88, -8.54),
    13: (40.42, -3.70), 14: (37.99, -1.13), 15: (42.81, -1.64), 16: (43.26, -2.93),
    17: (42.47, -2.45), 18: (35.89, -5.32), 19: (35.29, -2.94),
}

CCAA_CODE_TO_NAME = {
    1: "Andalucía", 2: "Aragón", 3: "Asturias, Principado de",
    4: "Balears, Illes", 5: "Canarias", 6: "Cantabria",
    7: "Castilla y León", 8: "Castilla - La Mancha", 9: "Cataluña",
    10: "Comunitat Valenciana", 11: "Extremadura", 12: "Galicia",
    13: "Madrid, Comunidad de", 14: "Murcia, Región de",
    15: "Navarra, Comunidad Foral de", 16: "País Vasco",
    17: "Rioja, La", 18: "Ceuta", 19: "Melilla",
}

ISLAND_PROVS = {
    "Balears (Illes)", "Palmas (Las)", "Santa Cruz de Tenerife", "Ceuta", "Melilla",
}
ISLAND_CCAA = {4, 5, 18, 19}

COASTAL_PROVS = {
    "Alicante/Alacant", "Almería", "Asturias", "Balears (Illes)", "Barcelona",
    "Cantabria", "Castellón/Castelló", "Ceuta", "Coruña (A)", "Cádiz", "Girona",
    "Granada", "Guipúzcoa", "Huelva", "Lugo", "Melilla", "Murcia", "Málaga",
    "Palmas (Las)", "Pontevedra", "Santa Cruz de Tenerife", "Tarragona",
    "Valencia/València", "Vizcaya",
}

_ORIG_TERRITORY = {4: "Baleares", 5: "Canarias", 18: "Ceuta", 19: "Melilla"}
_DEST_TERRITORY = {
    "Balears (Illes)": "Baleares",
    "Palmas (Las)": "Canarias",
    "Santa Cruz de Tenerife": "Canarias",
    "Ceuta": "Ceuta",
    "Melilla": "Melilla",
    "Extranjero": "Abroad",
}


def non_peninsular_crossing(df: pd.DataFrame) -> np.ndarray:
    """True when a domestic trip crosses between distinct peninsular/island/enclave territories."""
    ccaa_num = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce").fillna(-1).astype(int)
    orig = ccaa_num.map(_ORIG_TERRITORY).fillna("Mainland").to_numpy()
    dest = df["PROVDEST"].astype(str).map(_DEST_TERRITORY).fillna("Mainland").to_numpy()
    is_dom = (df["PAISDEST"].astype(str) == "España").to_numpy()
    crossing = is_dom & (dest != "Abroad") & (orig != dest) & ((orig != "Mainland") | (dest != "Mainland"))
    return crossing.astype(float)


def dist_km(df: pd.DataFrame) -> np.ndarray:
    """Great-circle km from home CCAA center to destination province (NaN abroad)."""
    ccaa_num = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce")
    a = np.radians(np.array([CCAA_XY.get(int(c) if np.isfinite(c) else -1, (np.nan, np.nan)) for c in ccaa_num], float))
    b = np.radians(np.array([PROV_XY.get(str(p), (np.nan, np.nan)) for p in df["PROVDEST"]], float))
    h = (
        np.sin((b[:, 0] - a[:, 0]) / 2) ** 2
        + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
