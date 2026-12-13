"""Purpose: distance from the traveller's home region to the destination province (feature DIST_KM).
Usage: imported by trees.py (fold_features); no script entry point.
Author: Claude
Date: 2026-12-02

External data (rule 7: public, free, only enriches predictors): approximate latitude/longitude of each
destination province capital and of the main city of each home region (INE CCAA codes 01-19).
Trips abroad (PROVDEST "Extranjero") get NaN: the survey only gives a world region for them.
Transport cost grows with distance; the trees could only learn it from 19 x 53 sparse region pairs.
"""

import numpy as np

PROV_XY = {"Albacete": (38.99, -1.86), "Alicante/Alacant": (38.35, -0.48), "Almería": (36.84, -2.46), "Asturias": (43.36, -5.85),
    "Badajoz": (38.88, -6.97), "Balears (Illes)": (39.57, 2.65), "Barcelona": (41.39, 2.17), "Burgos": (42.34, -3.70),
    "Cantabria": (43.46, -3.80), "Castellón/Castelló": (39.99, -0.05), "Ceuta": (35.89, -5.32), "Ciudad Real": (38.99, -3.93),
    "Coruña (A)": (43.36, -8.41), "Cuenca": (40.07, -2.13), "Cáceres": (39.47, -6.37), "Cádiz": (36.53, -6.29), "Córdoba": (37.88, -4.78),
    "Girona": (41.98, 2.82), "Granada": (37.18, -3.60), "Guadalajara": (40.63, -3.16), "Guipúzcoa": (43.32, -1.98), "Huelva": (37.26, -6.95),
    "Huesca": (42.14, -0.41), "Jaén": (37.77, -3.79), "León": (42.60, -5.57), "Lleida": (41.62, 0.62), "Lugo": (43.01, -7.56),
    "Madrid": (40.42, -3.70), "Melilla": (35.29, -2.94), "Murcia": (37.99, -1.13), "Málaga": (36.72, -4.42), "Navarra": (42.81, -1.64),
    "Ourense": (42.34, -7.86), "Palencia": (42.01, -4.53), "Palmas (Las)": (28.12, -15.43), "Pontevedra": (42.43, -8.64),
    "Rioja (La)": (42.47, -2.45), "Salamanca": (40.97, -5.66), "Santa Cruz de Tenerife": (28.47, -16.25), "Segovia": (40.95, -4.12),
    "Sevilla": (37.39, -5.98), "Soria": (41.76, -2.46), "Tarragona": (41.12, 1.25), "Teruel": (40.34, -1.11), "Toledo": (39.86, -4.02),
    "Valencia/València": (39.47, -0.38), "Valladolid": (41.65, -4.72), "Vizcaya": (43.26, -2.93), "Zamora": (41.50, -5.75),
    "Zaragoza": (41.65, -0.89), "Álava": (42.85, -2.67), "Ávila": (40.66, -4.70)}
CCAA_XY = {1: (37.3, -4.9), 2: (41.65, -0.89), 3: (43.36, -5.85), 4: (39.57, 2.65), 5: (28.3, -15.8), 6: (43.46, -3.80),
           7: (41.65, -4.72), 8: (39.86, -4.02), 9: (41.39, 2.17), 10: (39.47, -0.38), 11: (38.92, -6.34), 12: (42.88, -8.54),
           13: (40.42, -3.70), 14: (37.99, -1.13), 15: (42.81, -1.64), 16: (43.26, -2.93), 17: (42.47, -2.45), 18: (35.89, -5.32),
           19: (35.29, -2.94)}   # INE CCAA codes 01-19 -> main population centre


def dist_km(X):
    """PRE: raw rows with CCAA_RESIDENCIA (INE code) and PROVDEST.
    POST: great-circle km from the home region's main city to the destination province capital (NaN abroad)."""
    a = np.radians(np.array([CCAA_XY.get(c, (np.nan, np.nan)) for c in X["CCAA_RESIDENCIA"]], float))
    b = np.radians(np.array([PROV_XY.get(p, (np.nan, np.nan)) for p in X["PROVDEST"]], float))
    h = np.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))
