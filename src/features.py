"""Stage 2: Leak-free, domain-grounded feature engineering pipeline (zero snooping)."""

import hashlib
import os
import pickle

import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR
from .data_prep import COMMUTE, ORDINAL_MAPS, clean_frame
from .geo import CCAA_CODE_TO_NAME, COASTAL_PROVS, dist_km, non_peninsular_crossing
from .priors import (
    ANT_DAYS_MAP,
    GASTO_COLS,
    INGR_EUR_MAP,
    CleanNightlyRidgePrior,
    CompactTreeNightlyPrior,
    GroupedKNNPriorResidual,
    HierarchicalTargetEncoder,
    PayerPoissonPrior,
    abroad_luxury_domain_features,
    activity_polarity_features,
    booking_channel_v3,
    crossfit_prior,
    duration_scale,
    lodging_regime_v3,
    v25_physics_features,
)

LEGACY_BLOCKS = (
    "base_clean",
    "clean_domain",
    "clean_geo",
    "foreign_born",
    "abroad_lux",
    "peer_context",
    "priors",
    "hte",
)
ALL_BLOCKS = (*LEGACY_BLOCKS, "v25_physics", "knn_peer")

CACHE_VERSION = "v4_clean_c"

# Duplicate numeric mirrors dropped post-cache for CatBoost (which natively encodes the raw strings via Ordered TS)
CAT_ORDINAL_MIRRORS = {
    "NIVELEST_ORD",
    "TAMAMU_ORD",
    "URBA_ORD",
    "ANT_ALOJA_LOGDAYS",
    "ANT_TRANSP_LOGDAYS",
    "ANT_PAQ_LOGDAYS",
}
# Leaf-wise/branch features helpful for LightGBM/XGBoost, dropped post-cache for symmetric oblivious CatBoost
CAT_TREE_ONLY_DROPS = {
    "PAIS_X_LODGING_REGIME",
    "PAIS_X_PAQUETE",
}
# Unordered raw strings dropped post-cache for LightGBM/XGBoost/ET/Kernel (represented cleanly via *_ORD NaN-preserved numerics)
TREE_UNORDERED_ORD_STRS = {"NIVELEST", "TAMAMU", "URBA"}


def _clean_domain_block(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    out = pd.DataFrame(index=df_raw.index)

    trans = df["TRANSPRIN"].astype(str)
    aloja = df["ALOJAPRIN"].astype(str)
    out["IS_CRUISE"] = ((trans == "Crucero") | (aloja == "Crucero")).astype(float)

    miem = np.maximum(pd.to_numeric(df["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    miem15 = np.maximum(pd.to_numeric(df["MIEMV_15MAS"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    mh_raw = pd.to_numeric(df["MH"], errors="coerce").to_numpy(float)
    mh = np.maximum(np.where(np.isfinite(mh_raw), mh_raw, miem), 1.0)

    commute_skip = (df["TIPOVIAJ"].astype(str) == COMMUTE).to_numpy()
    out["TRULY_SOLO"] = np.where(commute_skip, np.nan, ((miem == 1.0) & (df["VIAJA_SOLO"] == "Sí")).astype(float))
    out["HAS_NON_HH_COMPANION"] = np.where(commute_skip, np.nan, ((miem == 1.0) & (df["VIAJA_SOLO"] == "No")).astype(float))
    out["ADULT_FRAC"] = np.clip(miem15 / miem, 0.0, 1.0)

    ingr_eur = df["INGR_HOG"].map(INGR_EUR_MAP).to_numpy(float)
    equiv_hh = 1.0 + 0.5 * np.maximum(mh - 1.0, 0.0)
    out["INGR_EQUIV_LOG"] = np.log(np.maximum(ingr_eur / equiv_hh, 1.0))  # NaN preserved for 'No contesta'
    out["INGR_NO_CONTESTA"] = (df["INGR_HOG"].astype(str) == "No contesta").astype(float)

    out["STARS_ORD"] = df["NESTR_PPAL"].map(ORDINAL_MAPS["NESTR_PPAL"]).to_numpy(float)  # NaN for No aplicable & No sabe
    out["IS_HOTEL_STARS_NOSABE"] = (df["NESTR_PPAL"].astype(str) == "No sabe").astype(float)

    for c in ("ANT_ALOJA", "ANT_TRANSP"):
        d_ant = df[c].map(ANT_DAYS_MAP).to_numpy(float)
        out[f"{c}_LOGDAYS"] = np.where(np.isfinite(d_ant), np.log1p(d_ant), np.nan)
        out[f"{c}_NOPROCEDE"] = (df[c].astype(str) == "No procede").astype(float)

    out["POSTTRIP_SURVEY_MISSING"] = df["GRADO_SATISF"].isna().astype(float)
    out["EMPLOYER_PAID_COUNT"] = sum(
        df[c].astype(str).str.contains("Empresa").to_numpy(float)
        for c in ("PAGO_ALOJA", "PAGO_TRANS", "PAGO_MANUT")
    )
    out["IS_ABROAD_WORK"] = (
        (df["PAISDEST"].astype(str) != "España")
        & df["TIPOVIAJ"].astype(str).isin(["Trabajo", COMMUTE])
    ).astype(float)

    _, acti_feats = activity_polarity_features(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    out["ACTI_BLOCK_STATE"] = acti_feats["ACTI_BLOCK_STATE"].to_numpy()
    out["N_ACTI_CLEAN"] = acti_feats["N_ACTI_CLEAN"].to_numpy()

    out["N_GASTO"] = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in GASTO_COLS)
    out["IS_MULTI_STAGE"] = (df["BLOQUE_ETAPAS"].astype(str) == "Sí").astype(float)

    out["NIVELEST_ORD"] = df["NIVELEST"].map(ORDINAL_MAPS["NIVELEST"]).to_numpy(float)
    out["TAMAMU_ORD"] = df["TAMAMU"].map(ORDINAL_MAPS["TAMAMU"]).to_numpy(float)
    out["URBA_ORD"] = df["URBA"].map(ORDINAL_MAPS["URBA"]).to_numpy(float)

    n_nights = np.maximum(pd.to_numeric(df["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    is_shared_paid_unit = (
        ((aloja == "Hotel o apartahotel") | aloja.str.startswith("Vivienda completa"))
        & (df["GASTO_ALOJA"].astype(str) == "Sí")
    ).to_numpy()
    out["NIGHTS_PER_SHARER_SHARED_UNIT"] = np.where(is_shared_paid_unit, n_nights / miem, 0.0)
    out["PAIS_X_LODGING_REGIME"] = (df["PAISDEST"].astype(str) + "|" + lodging_regime_v3(df).astype(str)).astype(object)
    out["PAIS_X_PAQUETE"] = (df["PAISDEST"].astype(str) + "|" + df["PAQUETE"].astype(str)).astype(object)
    return out


def _v25_extended_domain_block(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    """Activity polarity, full lead-time completeness, and RESERV_ALOJA channel features."""
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    out = v25_physics_features(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    _, af = activity_polarity_features(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    for c in ("N_HIGH_SPEND_ACTI", "IS_FAMILIA_ACTI", "ACTI_SPEND_RATIO"):
        out[c] = af[c].to_numpy()

    d_paq = df["ANT_PAQ"].map(ANT_DAYS_MAP).to_numpy(float) if "ANT_PAQ" in df.columns else np.full(len(df), np.nan)
    d_al = df["ANT_ALOJA"].map(ANT_DAYS_MAP).to_numpy(float)
    d_tr = df["ANT_TRANSP"].map(ANT_DAYS_MAP).to_numpy(float)
    out["ANT_PAQ_LOGDAYS"] = np.where(np.isfinite(d_paq), np.log1p(d_paq), np.nan)
    max_d = np.fmax(np.fmax(d_al, d_tr), d_paq)
    out["ANT_MAX_LOGDAYS"] = np.where(np.isfinite(max_d), np.log1p(max_d), np.nan)

    ra = df["RESERV_ALOJA"].fillna("").astype(str)
    ra_low = ra.str.lower()
    out["IS_INMOBILIARIA_ALOJA"] = ra_low.str.contains("inmobiliaria", regex=False).astype(float)
    aloja_ch = np.select(
        [
            ra_low.str.contains("agencia de viajes", regex=False) & ra_low.str.contains("web", regex=False),
            ra_low.str.contains("agencia de viajes", regex=False),
            ra_low.str.contains("inmobiliaria", regex=False),
            ra.str.startswith("A través de plataforma") | ra_low.str.contains("airbnb", regex=False),
            ra.str.startswith("Directamente") & ra_low.str.contains("web", regex=False),
            ra.str.startswith("Directamente"),
            ra == "No sabe",
        ],
        [
            "agency_online", "agency_offline", "inmobiliaria",
            "platform_web", "direct_online", "direct_offline", "no_sabe",
        ],
        default="no_aplicable" if not native_na_applicable else "NA",
    )
    aloja_s = pd.Series(aloja_ch, index=df_raw.index, dtype=object)
    if native_na_applicable:
        aloja_s = aloja_s.where(ra != "", np.nan)
    out["ALOJA_CHANNEL"] = aloja_s
    return out


def _clean_geo_block(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    is_dom = (df["PAISDEST"].astype(str) == "España").to_numpy(float)
    ccaa_num = pd.to_numeric(df["CCAA_RESIDENCIA"], errors="coerce").fillna(-1).astype(int)
    same_ccaa = is_dom * (ccaa_num.map(CCAA_CODE_TO_NAME).fillna("") == df["CCAADEST"].fillna("")).to_numpy(float)
    return pd.DataFrame({
        "IS_ABROAD": 1.0 - is_dom,
        "DEST_COASTAL": is_dom * df["PROVDEST"].isin(COASTAL_PROVS).to_numpy(float),
        "SAME_CCAA": same_ccaa,
        "NON_PENINSULAR_CROSSING": non_peninsular_crossing(df),
    }, index=df_raw.index)


def _foreign_born_block(
    df_raw: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> pd.DataFrame:
    df = clean_frame(df_raw, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    pais = df["PAISDEST"].astype(str)
    fb = df["PAISNAC"].astype(str) != "España"
    return pd.DataFrame(
        {
            "FOREIGN_BORN_ABROAD": ((pais != "España") & fb).astype(float),
            "FOREIGN_BORN_OUT_EU": (pais.isin(["América", "África", "Resto del mundo"]) & fb).astype(float),
        },
        index=df_raw.index,
    )


def _peer_context_block(
    X_raw_tr: pd.DataFrame,
    X_raw_va: pd.DataFrame,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zero-target-leakage, domestic-gated unsupervised peer-group context fitted strictly on X_raw_tr."""
    d_tr = clean_frame(X_raw_tr, apply_clean=apply_clean, native_na_applicable=native_na_applicable)
    d_va = clean_frame(X_raw_va, apply_clean=apply_clean, native_na_applicable=native_na_applicable)

    def _extract(df: pd.DataFrame):
        n = pd.to_numeric(df["NPERNOC"], errors="coerce").to_numpy(float)
        is_dom = (df["PAISDEST"].astype(str) == "España").to_numpy()
        km = np.where(is_dom, dist_km(df), np.nan)
        pais = df["PAISDEST"].astype(str)
        aloja = df["ALOJAPRIN"].astype(str)
        trans = df["TRANSPRIN"].astype(str)
        pa = pais + "|" + aloja
        pt = pais + "|" + trans
        prov = pd.Series(np.where(is_dom, df["PROVDEST"].astype(str), "__ABROAD__"), index=df.index)
        ng = sum((df[c].astype(str) == "Sí").to_numpy(float) for c in GASTO_COLS)
        ed = pd.to_numeric(df["EDAD"], errors="coerce").to_numpy(float)
        motiv = df["MOTIV"].astype(str)
        return n, is_dom, km, pa, pt, prov, trans, aloja, motiv, ng, ed

    n_tr, dom_tr, km_tr, pa_tr, pt_tr, pr_tr, tr_tr, al_tr, mo_tr, ng_tr, ed_tr = _extract(d_tr)
    g_n = float(np.nanmean(n_tr))
    g_ng = float(np.nanmean(ng_tr))
    g_ed = float(np.nanmean(ed_tr))
    g_km = float(np.nanmean(km_tr[dom_tr])) if dom_tr.any() and np.isfinite(km_tr[dom_tr]).any() else 200.0

    pa_mean_n = pd.Series(n_tr).groupby(pa_tr.to_numpy()).mean()
    pt_mean_n = pd.Series(n_tr).groupby(pt_tr.to_numpy()).mean()
    prov_mean_n = pd.Series(n_tr[dom_tr]).groupby(pr_tr.to_numpy()[dom_tr]).mean() if dom_tr.any() else pd.Series(dtype=float)
    prov_cnt = pd.Series(pr_tr.to_numpy()[dom_tr]).value_counts() if dom_tr.any() else pd.Series(dtype=int)
    tr_mean_km = pd.Series(km_tr[dom_tr]).groupby(tr_tr.to_numpy()[dom_tr]).mean() if dom_tr.any() else pd.Series(dtype=float)
    aloja_mean_ng = pd.Series(ng_tr).groupby(al_tr.to_numpy()).mean()
    motiv_mean_ed = pd.Series(ed_tr).groupby(mo_tr.to_numpy()).mean()

    def _build(df: pd.DataFrame) -> pd.DataFrame:
        n, dom, km, pa, pt, prov, tr, al, mo, ng, ed = _extract(df)
        m_pa = pa.map(pa_mean_n).fillna(g_n).to_numpy(float)
        m_pt = pt.map(pt_mean_n).fillna(g_n).to_numpy(float)
        m_pr = prov.map(prov_mean_n).fillna(g_n).to_numpy(float)
        c_pr = prov.map(prov_cnt).fillna(0.0).to_numpy(float)
        m_km = tr.map(tr_mean_km).fillna(g_km).to_numpy(float)
        m_ng = al.map(aloja_mean_ng).fillna(g_ng).to_numpy(float)
        m_ed = mo.map(motiv_mean_ed).fillna(g_ed).to_numpy(float)
        return pd.DataFrame(
            {
                "NPERNOC_DIFF_PA": n - m_pa,
                "NPERNOC_RATIO_PA": n / (m_pa + 1.0),
                "NPERNOC_RATIO_PT": n / (m_pt + 1.0),
                "NPERNOC_RATIO_PROV_DOM": np.where(dom, n / (m_pr + 1.0), np.nan),
                "DIST_RATIO_TRANS_DOM": np.where(dom & np.isfinite(km), km / (m_km + 1.0), np.nan),
                "N_GASTO_DIFF_ALOJA": ng - m_ng,
                "EDAD_DIFF_MOTIV": ed - m_ed,
                "LOG_FREQ_PROVDEST_DOM": np.where(dom, np.log1p(c_pr), np.nan),
            },
            index=df.index,
        )

    return _build(d_tr), _build(d_va)


class FeaturePipeline:
    """Fold-safe, modular feature assembly for trees, linear models, and kernel ridge."""

    def __init__(
        self,
        blocks: tuple[str, ...] = ALL_BLOCKS,
        apply_clean: bool = True,
        native_na_applicable: bool = False,
        duration_mode: str = "sqrt",
        prior_slope_mode: str = "sqrt",
        cat_as_str: bool = False,
        drop_prior_cols: bool = False,
        n_cv_folds: int = 5,
        preserve_all: bool = False,
    ):
        self.blocks = tuple(blocks)
        self.apply_clean = apply_clean
        self.native_na_applicable = native_na_applicable
        self.duration_mode = duration_mode
        self.prior_slope_mode = prior_slope_mode
        self.cat_as_str = cat_as_str
        self.drop_prior_cols = drop_prior_cols
        self.n_cv_folds = n_cv_folds
        self.preserve_all = preserve_all
        self.cat_categories_: dict[str, pd.Index] = {}
        self.cat_cols_: list[str] = []
        self.num_cols_: list[str] = []
        self.prior_oof_tr_: np.ndarray | None = None
        self.prior_pred_va_: np.ndarray | None = None
        self.nightly_oof_tr_: np.ndarray | None = None
        self.nightly_pred_va_: np.ndarray | None = None
        self.nightly_full_oof_tr_: np.ndarray | None = None
        self.nightly_full_pred_va_: np.ndarray | None = None
        self.payer_oof_tr_: np.ndarray | None = None
        self.payer_pred_va_: np.ndarray | None = None

    def _base_frame(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        df = clean_frame(df_raw, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
        d = dist_km(df)
        is_dom = (df["PAISDEST"].astype(str) == "España").to_numpy()
        df["LOG_DIST_KM_DOM"] = np.where(is_dom & np.isfinite(d), np.log1p(np.maximum(d, 0.0)), np.nan)
        df["LODGING_REGIME"] = lodging_regime_v3(df)
        df["BOOKING_CHANNEL"] = booking_channel_v3(df)
        return df

    @staticmethod
    def _post_filter_columns(tr: pd.DataFrame, va: pd.DataFrame, cat_as_str: bool, drop_prior_cols: bool):
        if cat_as_str:
            cb_drops = CAT_ORDINAL_MIRRORS | CAT_TREE_ONLY_DROPS
            drop_cb = [c for c in cb_drops if c in tr.columns]
            if drop_cb:
                tr = tr.drop(columns=drop_cb)
                va = va.drop(columns=drop_cb)
            # Mitigate CatBoost nan_mode='Min' (-inf trap) on hotel stars & domestic-gated HTEs
            if "STARS_ORD" in tr.columns and "IS_HOTEL_STARS_NOSABE" in tr.columns:
                for df_s in (tr, va):
                    st = df_s["STARS_ORD"].to_numpy(float)
                    ns = df_s["IS_HOTEL_STARS_NOSABE"].to_numpy(float) > 0.5
                    df_s["STARS_ORD"] = np.where(np.isfinite(st), st, np.where(ns, 3.2, 0.0))
            fb_col = "HTE_TRIP_REG" if "HTE_TRIP_REG" in tr.columns else ("HTE_PAIS_ALOJA_REG" if "HTE_PAIS_ALOJA_REG" in tr.columns else None)
            if fb_col is not None:
                for hc in ("HTE_CCAA_DOM", "HTE_PROV_DOM"):
                    if hc in tr.columns:
                        for df_s in (tr, va):
                            v = df_s[hc].to_numpy(float)
                            df_s[hc] = np.where(np.isfinite(v), v, df_s[fb_col].to_numpy(float))
        else:
            drop_tr = [c for c in TREE_UNORDERED_ORD_STRS if c in tr.columns]
            if drop_tr:
                tr = tr.drop(columns=drop_tr)
                va = va.drop(columns=drop_tr)

        if drop_prior_cols:
            drop_p = [c for c in ("OOF_NIGHTLY_RATE", "OOF_NIGHTLY_LOG") if c in tr.columns]
            if drop_p:
                tr = tr.drop(columns=drop_p)
                va = va.drop(columns=drop_p)
        return tr, va

    def fit_transform_fold(self, X_raw_tr: pd.DataFrame, y_tr: np.ndarray, X_raw_va: pd.DataFrame):
        """Fit all stateful feature blocks strictly on X_raw_tr and transform both tr and va."""
        tr = self._base_frame(X_raw_tr)
        va = self._base_frame(X_raw_va)

        if "clean_domain" in self.blocks:
            e_tr = _clean_domain_block(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            e_va = _clean_domain_block(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in e_tr.columns:
                tr[c], va[c] = e_tr[c].to_numpy(), e_va[c].to_numpy()

        if "clean_geo" in self.blocks:
            g_tr = _clean_geo_block(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            g_va = _clean_geo_block(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in g_tr.columns:
                tr[c], va[c] = g_tr[c].to_numpy(), g_va[c].to_numpy()

        if "foreign_born" in self.blocks:
            f_tr = _foreign_born_block(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            f_va = _foreign_born_block(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in f_tr.columns:
                tr[c], va[c] = f_tr[c].to_numpy(), f_va[c].to_numpy()

        if "abroad_lux" in self.blocks:
            al_tr = abroad_luxury_domain_features(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            al_va = abroad_luxury_domain_features(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in al_tr.columns:
                tr[c], va[c] = al_tr[c].to_numpy(), al_va[c].to_numpy()

        if "v25_compact" in self.blocks:
            vp_tr = _v25_extended_domain_block(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            vp_va = _v25_extended_domain_block(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            compact_cols = (
                "STARS_5_X_PAID_NIGHTS",
                "NM_PAID_ALOJA_NO_ETAPAS",
                "EMP_PAID_X_SQRTN",
                "BIENDUR_X_SQRTN",
                "IS_YACHT",
                "VIVIENDA_COMPLETA_PER_ADULT",
                "INE_PROV_ADR_LOG",
                "OFFICIAL_INE_LODG_EST",
                "IS_DUAL_NAT_ABROAD",
                "IS_FOREIGN_ONLY_ABROAD",
                "N_PAQ_ITEMS",
                "IS_FIRST_TIME_DEST",
                "N_HIGH_SPEND_ACTI",
                "IS_FAMILIA_ACTI",
                "PAGO_ALOJA_EMPRESA",
            )
            for c in compact_cols:
                tr[c], va[c] = vp_tr[c].to_numpy(), vp_va[c].to_numpy()
        elif "v25_physics" in self.blocks:
            vp_tr = _v25_extended_domain_block(X_raw_tr, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            vp_va = _v25_extended_domain_block(X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in vp_tr.columns:
                tr[c], va[c] = vp_tr[c].to_numpy(), vp_va[c].to_numpy()

        if "peer_context" in self.blocks:
            pc_tr, pc_va = _peer_context_block(X_raw_tr, X_raw_va, apply_clean=self.apply_clean, native_na_applicable=self.native_na_applicable)
            for c in pc_tr.columns:
                tr[c], va[c] = pc_tr[c].to_numpy(), pc_va[c].to_numpy()

        s_tr = duration_scale(X_raw_tr, self.duration_mode)
        s_va = duration_scale(X_raw_va, self.duration_mode)
        inc_prior_v25 = any(b in self.blocks for b in ("prior_v25", "v25_compact", "v25_physics"))

        if "priors" in self.blocks:
            inc_fb = "foreign_born" in self.blocks
            inc_al = "abroad_lux" in self.blocks
            # Keep OOF_NIGHTLY_* & Hessian weights smooth (alpha=25 concave, no v25 bloat) per verified stacking invariant
            p_tree_tr, p_tree_va, _ = crossfit_prior(
                CleanNightlyRidgePrior, X_raw_tr, y_tr, X_raw_va, n_folds=self.n_cv_folds,
                alpha=25.0, slope_mode="concave", include_foreign_born=inc_fb,
                include_abroad_lux=False, include_v25_physics=False,
            )
            # CleanNightly gets v25_physics (-2.37 EUR gain!); PayerPoisson stays clean without v25_physics (avoids Poisson exp blowup!)
            p_full_tr, p_full_va, _ = crossfit_prior(
                CleanNightlyRidgePrior, X_raw_tr, y_tr, X_raw_va, n_folds=self.n_cv_folds,
                alpha=10.0, slope_mode=self.prior_slope_mode, include_foreign_born=inc_fb,
                include_abroad_lux=inc_al, include_v25_physics=inc_prior_v25,
            )
            p_pay_tr, p_pay_va, _ = crossfit_prior(
                PayerPoissonPrior, X_raw_tr, y_tr, X_raw_va, n_folds=self.n_cv_folds,
                alpha=0.004, duration_mode=self.duration_mode, min_frequency=5,
                include_foreign_born=inc_fb, include_abroad_lux=inc_al, include_v25_physics=False,
            )

            self.nightly_oof_tr_ = p_tree_tr
            self.nightly_pred_va_ = p_tree_va
            self.nightly_full_oof_tr_ = p_full_tr
            self.nightly_full_pred_va_ = p_full_va
            self.payer_oof_tr_ = p_pay_tr
            self.payer_pred_va_ = p_pay_va
            self.prior_oof_tr_ = 0.55 * p_full_tr + 0.45 * p_pay_tr
            self.prior_pred_va_ = 0.55 * p_full_va + 0.45 * p_pay_va

            for df_out, pn, sc in ((tr, p_tree_tr, s_tr), (va, p_tree_va, s_va)):
                df_out["OOF_NIGHTLY_RATE"] = pn / sc
                df_out["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(pn, 0.0))
        else:
            self.nightly_oof_tr_ = None
            self.nightly_pred_va_ = None
            self.nightly_full_oof_tr_ = None
            self.nightly_full_pred_va_ = None
            self.payer_oof_tr_ = None
            self.payer_pred_va_ = None
            self.prior_oof_tr_ = None
            self.prior_pred_va_ = None

        if "knn_peer" in self.blocks and self.prior_oof_tr_ is not None:
            knn = GroupedKNNPriorResidual(k=45, duration_mode=self.duration_mode)
            k_tr, k_va = knn.fit_transform_pair(X_raw_tr, y_tr, self.prior_oof_tr_, X_raw_va, n_folds=self.n_cv_folds)
            for c in k_tr.columns:
                tr[c], va[c] = k_tr[c].to_numpy(), k_va[c].to_numpy()

        if "hte" in self.blocks:
            inc_hte_v25 = ("hte_v25" in self.blocks) or ("v25_physics" in self.blocks)
            hte = HierarchicalTargetEncoder(
                m_parent=3.0 if inc_hte_v25 else 5.0,
                m_child=10.0 if inc_hte_v25 else 15.0,
                duration_mode=self.duration_mode,
                enhanced_v25=inc_hte_v25,
                abroad_fallback=False,
            )
            h_tr, h_va = hte.fit_transform_pair(X_raw_tr, y_tr, X_raw_va, n_folds=self.n_cv_folds)
            for c in h_tr.columns:
                tr[c], va[c] = h_tr[c].to_numpy(), h_va[c].to_numpy()

        if not self.preserve_all:
            tr, va = self._post_filter_columns(tr, va, cat_as_str=self.cat_as_str, drop_prior_cols=self.drop_prior_cols)

        cat_cols = [c for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c])]
        if "CCAA_RESIDENCIA" in tr.columns and "CCAA_RESIDENCIA" not in cat_cols:
            cat_cols.append("CCAA_RESIDENCIA")
        self.cat_cols_ = cat_cols
        self.num_cols_ = [c for c in tr.columns if c not in cat_cols]

        if self.cat_as_str:
            for c in cat_cols:
                tr[c] = tr[c].astype(object).fillna("NA").astype(str)
                known = set(tr[c].unique())
                va_s = va[c].astype(object).fillna("NA").astype(str)
                va[c] = va_s.where(va_s.isin(known), "__UNK__")
        else:
            for c in cat_cols:
                tr[c] = tr[c].astype("category")
                self.cat_categories_[c] = tr[c].cat.categories
                known = va[c].where(va[c].isin(self.cat_categories_[c]))
                va[c] = known.astype(tr[c].dtype)

        return tr, va


_MEM_FEAT_CACHE: dict[str, tuple] = {}
FEAT_CACHE_DIR = ARTIFACTS_DIR / "feat_cache"


def _fold_cache_key(
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_raw_va: pd.DataFrame,
    blocks: tuple[str, ...],
    apply_clean: bool,
    native_na_applicable: bool,
    duration_mode: str,
    prior_slope_mode: str,
    n_cv_folds: int,
) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X_raw_tr, index=False).to_numpy(np.uint64).tobytes())
    h.update(pd.util.hash_pandas_object(X_raw_va, index=False).to_numpy(np.uint64).tobytes())
    h.update(np.asarray(y_tr, dtype=np.float64).round(2).tobytes())
    h.update(
        repr(
            (
                CACHE_VERSION,
                tuple(blocks),
                bool(apply_clean),
                bool(native_na_applicable),
                str(duration_mode),
                str(prior_slope_mode),
                int(n_cv_folds),
            )
        ).encode("utf-8")
    )
    return h.hexdigest()[:20]


def get_cached_fold_features(
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_raw_va: pd.DataFrame,
    blocks: tuple[str, ...] = ALL_BLOCKS,
    apply_clean: bool = True,
    native_na_applicable: bool = False,
    duration_mode: str = "sqrt",
    prior_slope_mode: str = "sqrt",
    cat_as_str: bool = False,
    drop_prior_cols: bool = False,
    n_cv_folds: int = 5,
):
    """Build or load leak-free fold features from memory/disk cache (full cols cached before post-filtering)."""
    key = _fold_cache_key(
        X_raw_tr, y_tr, X_raw_va, blocks, apply_clean, native_na_applicable, duration_mode, prior_slope_mode, n_cv_folds
    )
    entry = _MEM_FEAT_CACHE.get(key)
    if entry is None:
        FEAT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = FEAT_CACHE_DIR / f"{key}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                entry = pickle.load(f)
        else:
            base_pipe = FeaturePipeline(
                blocks=blocks,
                apply_clean=apply_clean,
                native_na_applicable=native_na_applicable,
                duration_mode=duration_mode,
                prior_slope_mode=prior_slope_mode,
                cat_as_str=False,
                drop_prior_cols=False,
                n_cv_folds=n_cv_folds,
                preserve_all=True,
            )
            tr_full, va_full = base_pipe.fit_transform_fold(X_raw_tr, y_tr, X_raw_va)
            entry = (
                tr_full,
                va_full,
                base_pipe.cat_cols_,
                base_pipe.prior_oof_tr_,
                base_pipe.prior_pred_va_,
                base_pipe.nightly_oof_tr_,
                base_pipe.nightly_pred_va_,
                base_pipe.nightly_full_oof_tr_,
                base_pipe.nightly_full_pred_va_,
                base_pipe.payer_oof_tr_,
                base_pipe.payer_pred_va_,
            )
            tmp = path.with_suffix(f".tmp.{os.getpid()}")
            with open(tmp, "wb") as f:
                pickle.dump(entry, f)
            os.replace(tmp, path)
        if len(_MEM_FEAT_CACHE) > 24:
            _MEM_FEAT_CACHE.clear()
        _MEM_FEAT_CACHE[key] = entry

    (
        tr_full, va_full, cat_cols_full,
        prior_tr, prior_va, nightly_tr, nightly_va, nightly_full_tr, nightly_full_va, payer_tr, payer_va,
    ) = entry
    tr = tr_full.copy()
    va = va_full.copy()
    tr, va = FeaturePipeline._post_filter_columns(tr, va, cat_as_str=cat_as_str, drop_prior_cols=drop_prior_cols)

    cat_set = set(cat_cols_full)
    cat_cols = [c for c in tr.columns if c in cat_set]
    num_cols = [c for c in tr.columns if c not in cat_set]

    if cat_as_str:
        for c in cat_cols:
            tr[c] = tr[c].astype(object).fillna("NA").astype(str)
            known = set(tr[c].unique())
            va_s = va[c].astype(object).fillna("NA").astype(str)
            va[c] = va_s.where(va_s.isin(known), "__UNK__")

    pipe = FeaturePipeline(
        blocks=blocks,
        apply_clean=apply_clean,
        native_na_applicable=native_na_applicable,
        duration_mode=duration_mode,
        prior_slope_mode=prior_slope_mode,
        cat_as_str=cat_as_str,
        drop_prior_cols=drop_prior_cols,
        n_cv_folds=n_cv_folds,
    )
    pipe.cat_cols_ = cat_cols
    pipe.num_cols_ = num_cols
    pipe.prior_oof_tr_ = prior_tr
    pipe.prior_pred_va_ = prior_va
    pipe.nightly_oof_tr_ = nightly_tr
    pipe.nightly_pred_va_ = nightly_va
    pipe.nightly_full_oof_tr_ = nightly_full_tr
    pipe.nightly_full_pred_va_ = nightly_full_va
    pipe.payer_oof_tr_ = payer_tr
    pipe.payer_pred_va_ = payer_va
    return tr, va, pipe
