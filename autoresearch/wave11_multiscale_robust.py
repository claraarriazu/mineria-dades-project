"""Wave 11: Multi-Scale Duration Targets + IRLS Robust Training + External Spain Geo/Economic Features.

External public data (Rule 7: public, free INE / Spanish geography facts):
  - `ORIGIN_GDP_PC`: approximate INE regional GDP per capita (thousands EUR) for CCAA_RESIDENCIA 1..19.
  - `DEST_COASTAL`: whether the destination province has a coastline (August beach/summer tourism).
  - `DEST_TOURISM_TIER`: August summer accommodation price tier (3=Balears/Girona/Málaga/Barcelona/Madrid,
    2=Canarias/Alicante/Cádiz/Valencia/Tarragona/Guipúzcoa/Vizcaya/Cantabria/Asturias/Pontevedra, 1=other Spain, 0=abroad).
  - `SAME_CCAA`: travelling within one's own autonomous community.
  - `TRAVEL_PARTY_FRAC`: MIEMV / max(MH, 1) (fraction of household travelling together).
  - `GRADO_SATISF_ISNA`: missingness flag (mean 334 EUR when NA vs 610 EUR when answered!).
  - `IS_MULTI_STAGE`: BLOQUE_ETAPAS == "Sí" (mean 1010 EUR vs 468 EUR!).

Models (all 20 grouped dev folds, lockbox untouched):
  1. `lgb_raw_y_tw15`:      Direct raw euros y (power=0.0, NO sqrt(N+5) transform!) + Tweedie 1.5
  2. `lgb_pow75_tw15`:      Near-linear duration target y / (N + 8)^0.75 + Tweedie 1.5
  3. `lgb_pow25_tw15`:      Weak duration target y / (N + 3)^0.25 + Tweedie 1.5
  4. `lgb_irls_robust_tw15`: 2-pass IRLS outlier-downweighted training (train-only weights)
  5. `cat_raw_y_tw15`:      CatBoost Tweedie 1.5 on direct raw euros y (power=0.0)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7

# Public INE regional GDP per capita (thousands EUR, ~2024) by INE CCAA code 1..19
CCAA_GDP_PC = {
    1: 23.2,   # Andalucía
    2: 35.4,   # Aragón
    3: 28.1,   # Asturias
    4: 34.4,   # Balears
    5: 24.3,   # Canarias
    6: 28.5,   # Cantabria
    7: 29.7,   # Castilla y León
    8: 25.8,   # Castilla-La Mancha
    9: 35.3,   # Cataluña
    10: 27.6,  # Comunitat Valenciana
    11: 23.6,  # Extremadura
    12: 28.6,  # Galicia
    13: 42.2,  # Madrid
    14: 25.9,  # Murcia
    15: 37.1,  # Navarra
    16: 39.5,  # País Vasco
    17: 32.8,  # La Rioja
    18: 22.8,  # Ceuta
    19: 20.5,  # Melilla
}

# INE CCAA code -> official CCAADEST label prefix for SAME_CCAA matching
CCAA_CODE_TO_NAME = {
    1: "Andalucía", 2: "Aragón", 3: "Asturias, Principado de", 4: "Balears, Illes",
    5: "Canarias", 6: "Cantabria", 7: "Castilla y León", 8: "Castilla - La Mancha",
    9: "Cataluña", 10: "Comunitat Valenciana", 11: "Extremadura", 12: "Galicia",
    13: "Madrid, Comunidad de", 14: "Murcia, Región de", 15: "Navarra, Comunidad Foral de",
    16: "País Vasco", 17: "Rioja, La", 18: "Ceuta", 19: "Melilla",
}

COASTAL_PROVS = {
    "Alicante/Alacant", "Almería", "Asturias", "Balears (Illes)", "Barcelona",
    "Cantabria", "Castellón/Castelló", "Ceuta", "Coruña (A)", "Cádiz", "Girona",
    "Granada", "Guipúzcoa", "Huelva", "Lugo", "Melilla", "Murcia", "Málaga",
    "Palmas (Las)", "Pontevedra", "Santa Cruz de Tenerife", "Tarragona",
    "Valencia/València", "Vizcaya",
}

TIER3_PROVS = {"Balears (Illes)", "Girona", "Málaga", "Barcelona", "Madrid"}
TIER2_PROVS = {
    "Palmas (Las)", "Santa Cruz de Tenerife", "Alicante/Alacant", "Cádiz",
    "Valencia/València", "Tarragona", "Guipúzcoa", "Vizcaya", "Cantabria",
    "Asturias", "Pontevedra", "Coruña (A)", "Sevilla", "Granada",
}


def external_geo_extra_features(df):
    """Zero-leakage external Spain geo/economic + unused survey column features."""
    out = pd.DataFrame(index=df.index)
    out["ORIGIN_GDP_PC"] = df["CCAA_RESIDENCIA"].map(CCAA_GDP_PC).fillna(30.0).to_numpy(float)
    out["DEST_COASTAL"] = df["PROVDEST"].isin(COASTAL_PROVS).astype(float)
    tier = np.where(
        df["PAISDEST"] != "España", 0.0,
        np.where(df["PROVDEST"].isin(TIER3_PROVS), 3.0,
        np.where(df["PROVDEST"].isin(TIER2_PROVS), 2.0, 1.0))
    )
    out["DEST_TOURISM_TIER"] = tier
    res_ccaa_name = df["CCAA_RESIDENCIA"].map(CCAA_CODE_TO_NAME).fillna("")
    out["SAME_CCAA"] = (res_ccaa_name == df["CCAADEST"].fillna("")).astype(float)
    out["SEA_CROSSING"] = (
        df["PROVDEST"].isin(s7.ISLAND_PROVS) ^ df["CCAA_RESIDENCIA"].isin([4, 5, 18, 19])
    ).astype(float)

    # Unused / under-used survey columns
    mh = np.maximum(pd.to_numeric(df["MH"], errors="coerce").fillna(df["MIEMV"]).to_numpy(float), 1.0)
    miem = np.maximum(df["MIEMV"].to_numpy(float), 1.0)
    out["TRAVEL_PARTY_FRAC"] = np.clip(miem / mh, 0.0, 2.0)
    out["ADULT_FRAC"] = np.clip(df["MIEMV_15MAS"].to_numpy(float) / miem, 0.0, 1.0)
    out["HAS_VIVSEC"] = (df["VIVSEC"] == "Sí").astype(float)
    out["GRADO_SATISF_ISNA"] = df["GRADO_SATISF"].isna().astype(float)
    out["IS_MULTI_STAGE"] = (df["BLOQUE_ETAPAS"] == "Sí").astype(float)
    return out


def _prep_wave11(X_tr, y_tr, X_va, with_hte=True):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    o_tr, o_va = survey_ordinals.ordinal_features(X_tr), survey_ordinals.ordinal_features(X_va)
    g_tr, g_va = external_geo_extra_features(X_tr), external_geo_extra_features(X_va)
    adds = [(o_tr, o_va), (g_tr, g_va)]
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return tr, va


def _fit_lgb_scale(X_tr, y_tr, X_va, offset, power, seed_base):
    tr, va = _prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    if power == 0.0:
        s_tr = np.ones(len(X_tr), dtype=float)
        s_va = np.ones(len(X_va), dtype=float)
    else:
        s_tr = (X_tr["NPERNOC"].to_numpy(float) + offset) ** power
        s_va = (X_va["NPERNOC"].to_numpy(float) + offset) ** power
    preds = []
    for i in range(3):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1250, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + seed_base + i, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_raw_y_tw15(X_tr, y_tr, X_va):
    return _fit_lgb_scale(X_tr, y_tr, X_va, offset=0.0, power=0.0, seed_base=1100)


def fit_predict_lgb_pow75_tw15(X_tr, y_tr, X_va):
    return _fit_lgb_scale(X_tr, y_tr, X_va, offset=8.0, power=0.75, seed_base=1200)


def fit_predict_lgb_pow25_tw15(X_tr, y_tr, X_va):
    return _fit_lgb_scale(X_tr, y_tr, X_va, offset=3.0, power=0.25, seed_base=1300)


def fit_predict_lgb_irls_robust_tw15(X_tr, y_tr, X_va):
    """2-pass IRLS robust training: downweight extreme training outliers inside tr only."""
    tr, va = _prep_wave11(X_tr, y_tr, X_va, with_hte=True)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)

    # Pass 1: inner grouped OOF predictions to identify extreme training residuals
    oof_p1 = np.empty(len(X_tr), dtype=float)
    for itr, iva in prepare._folds(prepare.make_groups(X_tr), 0):
        m1 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=800, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, random_state=trees.RS + 1400,
            n_jobs=2, verbose=-1,
        )
        m1.fit(tr.iloc[itr], y_tr[itr] / s_tr[itr], sample_weight=s_tr[itr] ** 2)
        oof_p1[iva] = m1.predict(tr.iloc[iva]) * s_tr[iva]

    # Smooth Cauchy robust downweight (only affects |err| > 1000 EUR; normal trips ~1.0)
    abs_err = np.abs(y_tr - oof_p1)
    w_rob = 1.0 / (1.0 + (abs_err / 1200.0) ** 2)
    w_final = (s_tr ** 2) * w_rob

    preds = []
    for i in range(3):
        m2 = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            n_estimators=1250, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=trees.RS + 1410 + i, n_jobs=2, verbose=-1,
        )
        m2.fit(tr, y_tr / s_tr, sample_weight=w_final)
        preds.append(m2.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_cat_raw_y_tw15(X_tr, y_tr, X_va):
    """CatBoost Tweedie 1.5 directly on raw euros y (NO sqrt(N+5) transform!)."""
    tr, va = trees.fold_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    g_tr, g_va = external_geo_extra_features(X_tr), external_geo_extra_features(X_va)
    for c in g_tr.columns:
        tr[c] = g_tr[c].to_numpy()
        va[c] = g_va[c].to_numpy()
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    preds = []
    for seed in (trees.RS + 1500, trees.RS + 1501):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=6, verbose=0,
        )
        model.fit(tr_c, y_tr, cat_features=cat_cols)
        preds.append(model.predict(va_c))
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_raw_y_tw15": fit_predict_lgb_raw_y_tw15,
    "lgb_pow75_tw15": fit_predict_lgb_pow75_tw15,
    "lgb_pow25_tw15": fit_predict_lgb_pow25_tw15,
    "lgb_irls_robust_tw15": fit_predict_lgb_irls_robust_tw15,
    "cat_raw_y_tw15": fit_predict_cat_raw_y_tw15,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
