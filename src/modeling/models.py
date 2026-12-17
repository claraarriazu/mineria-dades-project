"""Fit one spending predictor per fold and convert its forecasts to euros."""

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor, early_stopping
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.config import NON_MARKET_LODGING, SEED, seed_everything
from src.preprocessing.data_prep import duplicate_sample_weights, train_outlier_weights
from src.preprocessing.features import ALL_BLOCKS, SVR_KEY_CATS_V31, FeaturePipeline, get_cached_fold_features
from src.modeling.priors import (
    CleanNightlyRidgePrior,
    GroupedKNNPriorResidual,
    PayerPoissonPrior,
    crossfit_prior,
    duration_scale,
)
from src.evaluation.validation import check_predictions, grouped_folds, make_groups, rmse

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
warnings.filterwarnings("ignore", message=".*eval_set.*")


@dataclass
class ModelConfig:
    """Configuration for a strictly leak-free pipeline model run."""

    model_type: str
    blocks: tuple[str, ...] = ALL_BLOCKS
    apply_clean: bool = True
    native_na_applicable: bool = False
    duration_mode: str = "sqrt"
    prior_slope_mode: str = "sqrt"
    dup_weight_mode: str = "none"
    outlier_weight_mode: str = "none"
    drop_prior_cols: bool = False
    n_inner_folds: int = 2
    params: dict = field(default_factory=dict)


def _augment_payer_df(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    pipe_obj: FeaturePipeline,
    mode: str,
    p: dict,
):
    if mode != "payer_ratio" or not p.get("add_nightly_to_payer", False):
        return df_tr, df_va
    assert pipe_obj.nightly_oof_tr_ is not None and pipe_obj.payer_oof_tr_ is not None
    assert pipe_obj.nightly_pred_va_ is not None and pipe_obj.payer_pred_va_ is not None
    df_tr, df_va = df_tr.copy(), df_va.copy()
    df_tr["NIGHTLY_TO_PAYER"] = pipe_obj.nightly_oof_tr_ / np.maximum(pipe_obj.payer_oof_tr_, 1.0)
    df_va["NIGHTLY_TO_PAYER"] = pipe_obj.nightly_pred_va_ / np.maximum(pipe_obj.payer_pred_va_, 1.0)
    if p.get("add_nightly_log", False):
        df_tr["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(pipe_obj.nightly_oof_tr_, 0.0))
        df_va["OOF_NIGHTLY_LOG"] = np.log1p(np.maximum(pipe_obj.nightly_pred_va_, 0.0))
    return df_tr, df_va


def _disagree_mask(df_raw: pd.DataFrame, exclude_etapas: bool = False) -> np.ndarray:
    m = (
        df_raw["ALOJAPRIN"].astype(str).isin(NON_MARKET_LODGING)
        & (df_raw["GASTO_ALOJA"].astype(str) == "Sí")
    )
    if exclude_etapas and "BLOQUE_ETAPAS" in df_raw.columns:
        m = m & (df_raw["BLOQUE_ETAPAS"].astype(str) != "Sí")
    return m.to_numpy(bool)


def _clip_numeric_to_train(tr_df: pd.DataFrame, va_df: pd.DataFrame, num_cols: list[str]):
    """Clip numeric features to train [p01..max] bounds (prevents M5 linear leaf extrapolation blowup)."""
    tr_c, va_c = tr_df.copy(), va_df.copy()
    for c in num_cols:
        col_tr = tr_c[c].to_numpy(float)
        fin = np.isfinite(col_tr)
        if not fin.any():
            continue
        lo, hi = float(np.nanmin(col_tr[fin])), float(np.nanmax(col_tr[fin]))
        med = float(np.nanmedian(col_tr[fin]))
        tr_c[c] = np.where(fin, col_tr, med)
        col_va = va_c[c].to_numpy(float)
        va_c[c] = np.clip(np.where(np.isfinite(col_va), col_va, med), lo, hi)
    return tr_c, va_c


def _combined_weights(
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    base_w: np.ndarray,
    cfg: ModelConfig,
    normalize_mean: bool = True,
) -> np.ndarray:
    dw = duplicate_sample_weights(X_raw_tr, cfg.dup_weight_mode)
    ow = train_outlier_weights(X_raw_tr, y_tr, cfg.outlier_weight_mode)
    w = np.asarray(base_w, dtype=float) * dw * ow
    return (w / max(float(w.mean()), 1e-12)) if normalize_mean else w


def _price_weighted_cost(amount, rate, floor):
    """Combine aligned euro estimates. Ridge gets 10% at a €200 midpoint and 50% from €1,000."""
    midpoint = (amount + rate) / 2
    return np.maximum(floor, rate + np.minimum(midpoint / 1000, 1) * (midpoint - rate))


def _resolve_target_setup(
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_raw_va: pd.DataFrame,
    pipe: FeaturePipeline,
    cfg: ModelConfig,
    mode: str,
    alpha: float,
    tweedie_power: float = 1.5,
):
    """Build target, multiplier, baseline offset, and unit-mean weights with an explicit prior contract."""
    s_tr = duration_scale(X_raw_tr, cfg.duration_mode)
    s_va = duration_scale(X_raw_va, cfg.duration_mode)
    norm_w = bool(cfg.params.get("normalize_weights", True))
    w_scale = float(cfg.params.get("weight_scale", 1.0))
    needs_prior = (alpha > 0.0) or (
        mode in ("payer_ratio", "resid_rmse", "linear_resid", "resid_wls", "nightly_resid_wls")
    )
    if needs_prior and "priors" not in cfg.blocks:
        raise ValueError(
            f"Config mode={mode}, alpha={alpha} requires 'priors' in blocks (silent prior injection is forbidden)."
        )

    if mode == "raw_tweedie":
        w_tr = _combined_weights(X_raw_tr, y_tr, np.ones(len(y_tr), dtype=float), cfg, normalize_mean=norm_w) * w_scale
        return y_tr.astype(float), w_tr, np.ones(len(y_tr), dtype=float), np.ones(len(X_raw_va), dtype=float), None, None

    if mode == "payer_ratio":
        assert pipe.payer_oof_tr_ is not None and pipe.payer_pred_va_ is not None
        c_tr, c_va = pipe.payer_oof_tr_, pipe.payer_pred_va_
        target_tr = y_tr / c_tr
        # Exact Tweedie euro-MSE variance scaling: Var(y/c) ~ c^(p - 2), inverse-variance weight = c^(2 - p)
        base_w = np.maximum(c_tr, 10.0) ** (2.0 - tweedie_power)
        w_tr = _combined_weights(X_raw_tr, y_tr, base_w, cfg, normalize_mean=norm_w) * w_scale
        return target_tr, w_tr, c_tr, c_va, None, None

    if mode in ("resid_rmse", "linear_resid", "resid_wls", "nightly_resid_wls"):
        if mode == "nightly_resid_wls":
            c_tr = pipe.nightly_full_oof_tr_ if pipe.nightly_full_oof_tr_ is not None else pipe.nightly_oof_tr_
            c_va = pipe.nightly_full_pred_va_ if pipe.nightly_full_pred_va_ is not None else pipe.nightly_pred_va_
        elif cfg.params.get("nightly_share") == "by_price":
            floor = float(cfg.params["pred_floor"])
            c_tr = _price_weighted_cost(pipe.nightly_full_oof_tr_, pipe.payer_oof_tr_, floor)
            c_va = _price_weighted_cost(pipe.nightly_full_pred_va_, pipe.payer_pred_va_, floor)
        elif "nightly_share" in cfg.params:
            share = float(cfg.params["nightly_share"])
            if not 0 <= share <= 1:
                raise ValueError("nightly_share must be between 0 and 1")
            c_tr = share * pipe.nightly_full_oof_tr_ + (1 - share) * pipe.payer_oof_tr_
            c_va = share * pipe.nightly_full_pred_va_ + (1 - share) * pipe.payer_pred_va_
        else:
            c_tr, c_va = pipe.prior_oof_tr_, pipe.prior_pred_va_
        assert c_tr is not None and c_va is not None
        # Adjust residual variance without changing the exposure used when fitting the priors.
        power = float(cfg.params.get("residual_power", 1.0))
        s_tr, s_va = s_tr ** power, s_va ** power
        target_tr = (y_tr - c_tr) / s_tr
        if mode in ("resid_wls", "nightly_resid_wls") or (mode == "linear_resid" and float(cfg.params.get("gamma_wls", 0.0)) > 0.0):
            gamma_wls = float(cfg.params.get("gamma_wls", 0.50))
            base_w = (s_tr ** 2) * ((np.clip(c_tr, 50.0, 6000.0) / 500.0) ** (-gamma_wls))
        else:
            base_w = s_tr ** 2
        w_tr = _combined_weights(X_raw_tr, y_tr, base_w, cfg, normalize_mean=norm_w) * w_scale
        return target_tr, w_tr, s_tr, s_va, c_tr, c_va

    # Standard Tweedie / ExtraTrees rate target
    if alpha > 0.0:
        assert pipe.nightly_oof_tr_ is not None
        rate_est = np.clip(pipe.nightly_oof_tr_ / s_tr, 10.0, 2000.0)
        h_fac = (rate_est / 100.0) ** alpha
        raw_w = (s_tr ** 2) * (h_fac / h_fac.mean())
    else:
        # Pure Zero-Prior objective: never touches any prior
        raw_w = s_tr ** 2
    target_tr = y_tr / s_tr
    w_tr = _combined_weights(X_raw_tr, y_tr, raw_w, cfg, normalize_mean=norm_w) * w_scale
    return target_tr, w_tr, s_tr, s_va, None, None


def _to_euro(pred_scaled: np.ndarray, mult: np.ndarray, base: np.ndarray | None) -> np.ndarray:
    eur = pred_scaled * mult
    if base is not None:
        eur = base + eur
    return np.maximum(eur, 0.0)


def _make_lgb_euro_feval(y_true_eur: np.ndarray, mult: np.ndarray, base: np.ndarray | None = None):
    def feval(_y_true_dummy: np.ndarray, y_pred_scaled: np.ndarray):
        return "euro_rmse", rmse(y_true_eur, _to_euro(y_pred_scaled, mult, base)), False

    return feval


def _make_xgb_euro_metric(y_true_eur: np.ndarray, mult: np.ndarray, base: np.ndarray | None = None):
    def metric(_y_true_dummy: np.ndarray, y_pred_scaled: np.ndarray, sample_weight=None):
        return rmse(y_true_eur, _to_euro(y_pred_scaled, mult, base))

    return metric


# ---------------------------------------------------------------------------
# 1. Linear / GLM Structural Prior Blend (strictly nested inner-OOF NNLS)
# ---------------------------------------------------------------------------

def _fit_linear_structural(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    seed_everything(seed)
    inc_fb = "foreign_born" in cfg.blocks
    p1_tr, p1_va, m1 = crossfit_prior(
        PayerPoissonPrior, X_raw_tr, y_tr, X_raw_va, alpha=0.004, duration_mode=cfg.duration_mode, min_frequency=5
    )
    p2_tr, p2_va, m2 = crossfit_prior(
        CleanNightlyRidgePrior, X_raw_tr, y_tr, X_raw_va, alpha=10.0, slope_mode="sqrt", include_foreign_born=inc_fb
    )
    p3_tr, p3_va, m3 = crossfit_prior(
        CleanNightlyRidgePrior, X_raw_tr, y_tr, X_raw_va, alpha=25.0, slope_mode="concave", include_foreign_born=inc_fb
    )

    P_tr = np.column_stack([p1_tr, p2_tr, p3_tr])
    P_va = np.column_stack([p1_va, p2_va, p3_va])

    def _fit_simplex(A, b):
        res = minimize(
            lambda w: float(np.mean((b - A @ w) ** 2)),
            x0=np.array([0.40, 0.25, 0.35]),
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w_out = np.maximum(res.x, 0.0)
        return w_out / max(w_out.sum(), 1e-12)

    groups = make_groups(X_raw_tr)
    inner_oof = np.empty(len(y_tr), dtype=float)
    for itr, iva in grouped_folds(groups, 0, n_folds=5):
        w_in = _fit_simplex(P_tr[itr], y_tr[itr])
        inner_oof[iva] = np.maximum(P_tr[iva] @ w_in, 0.0)

    w = _fit_simplex(P_tr, y_tr)
    pred_va = check_predictions(np.maximum(P_va @ w, 0.0), len(X_raw_va))
    train_fit = np.maximum(
        w[0] * m1.predict(X_raw_tr) + w[1] * m2.predict(X_raw_tr) + w[2] * m3.predict(X_raw_tr),
        0.0,
    )
    info = {
        "train_rmse": rmse(y_tr, train_fit),
        "inner_val_rmse": rmse(y_tr, inner_oof),
        "best_iter_mean": None,
        "weights": w.round(4).tolist(),
    }
    models = {"m1": m1, "m2": m2, "m3": m3, "w": w} if return_models else None
    return pred_va, inner_oof, info, models


# ---------------------------------------------------------------------------
# 2. LightGBM Family (strictly nested inner-CV ES calibration -> 100% X_tr refit)
# ---------------------------------------------------------------------------

def _fit_lgb_es(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    seed_everything(seed)
    p = {
        "mode": "tweedie",  # "tweedie" | "payer_ratio" | "resid_rmse" | "resid_wls" | "nightly_resid_wls" | "linear_resid" | "extratrees"
        "tweedie_variance_power": 1.25,
        "alpha": 0.20,
        "n_estimators": 3200,
        "min_iter": 350,
        "learning_rate": 0.015,
        "max_depth": 4,
        "num_leaves": 12,
        "min_child_samples": 20,
        "subsample": 0.70,
        "colsample_bytree": 0.45,
        "reg_lambda": 35.0,
        "reg_alpha": 1.0,
        "min_data_per_group": 100,
        "cat_smooth": 10.0,
        "max_cat_to_onehot": 4,
        "early_stopping_rounds": 150,
        "n_seeds": 5,
        **cfg.params,
    }
    mode = p["mode"]
    is_mse_mode = mode in ("resid_rmse", "resid_wls", "nightly_resid_wls", "linear_resid")
    obj_override = p.get("objective")
    disagrees_fb = bool(p.get("disagrees_fallback", False))
    disagrees_ex_et = bool(p.get("disagrees_exclude_etapas", False))
    drop_hte = bool(p.get("drop_hte", False))

    def _post_euro(pred_scaled: np.ndarray, mult: np.ndarray, base: np.ndarray | None, X_raw: pd.DataFrame) -> np.ndarray:
        eur = _to_euro(pred_scaled, mult, base)
        if disagrees_fb and base is not None:
            eur = np.where(_disagree_mask(X_raw, exclude_etapas=disagrees_ex_et), np.maximum(base, 0.0), eur)
        return eur

    def make_lgb(n_est: int, rs: int, for_es: bool) -> LGBMRegressor:
        obj = obj_override if obj_override is not None else ("regression" if is_mse_mode else "tweedie")
        kw = dict(
            objective=obj,
            extra_trees=bool(p.get("extra_trees", mode == "extratrees")),
            n_estimators=n_est,
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            num_leaves=p["num_leaves"],
            min_child_samples=p["min_child_samples"],
            subsample=p["subsample"],
            subsample_freq=1,
            colsample_bytree=p["colsample_bytree"],
            reg_lambda=p["reg_lambda"],
            reg_alpha=p["reg_alpha"],
            min_data_per_group=p["min_data_per_group"],
            cat_smooth=p["cat_smooth"],
            max_cat_to_onehot=p["max_cat_to_onehot"],
            random_state=rs,
            n_jobs=int(os.environ.get("ETR_N_JOBS", "4")),
            verbose=-1,
        )
        if obj == "tweedie":
            kw["tweedie_variance_power"] = p["tweedie_variance_power"]
        elif obj == "huber":
            kw["alpha"] = float(p.get("huber_alpha", 100.0))
        if mode == "linear_resid":
            kw["linear_tree"] = True
            kw["linear_lambda"] = float(p.get("linear_lambda", 60.0))
        if for_es:
            kw["metric"] = "None"
        return LGBMRegressor(**kw)

    if cfg.n_inner_folds > 0:
        groups = make_groups(X_raw_tr)
        inner_oof = np.empty(len(y_tr), dtype=float)
        best_iters = []
        for f_in, (itr, iva) in enumerate(grouped_folds(groups, 0, n_folds=cfg.n_inner_folds)):
            in_tr_df, in_va_df, in_pipe = get_cached_fold_features(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva],
                blocks=cfg.blocks, apply_clean=cfg.apply_clean,
                native_na_applicable=cfg.native_na_applicable,
                duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
                cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
                drop_hte=drop_hte, n_cv_folds=4,
            )
            in_tr_df, in_va_df = _augment_payer_df(in_tr_df, in_va_df, in_pipe, mode, p)
            if mode == "linear_resid":
                in_tr_df, in_va_df = _clip_numeric_to_train(in_tr_df, in_va_df, in_pipe.num_cols_)
            t_in_tr, w_in_tr, _, mult_in_va, _, base_in_va = _resolve_target_setup(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva], in_pipe, cfg,
                mode, p["alpha"], p["tweedie_variance_power"],
            )
            w_in_va = np.ones(len(iva), dtype=float)

            y_in_va_scaled = (y_tr[iva] - (0.0 if base_in_va is None else base_in_va)) / mult_in_va
            eval_fn = _make_lgb_euro_feval(y_tr[iva], mult_in_va, base_in_va)
            m_es = make_lgb(p["n_estimators"], seed + 100 * f_in, for_es=True)
            m_es.fit(
                in_tr_df, t_in_tr, sample_weight=w_in_tr,
                eval_set=[(in_va_df, y_in_va_scaled)],
                eval_sample_weight=[w_in_va],
                eval_metric=eval_fn,
                callbacks=[early_stopping(p["early_stopping_rounds"], first_metric_only=True, verbose=False)],
            )
            best_it = int(m_es.best_iteration_ or p["n_estimators"])
            best_iters.append(best_it)
            inner_oof[iva] = _post_euro(
                m_es.predict(in_va_df, num_iteration=best_it), mult_in_va, base_in_va, X_raw_tr.iloc[iva]
            )

        n_refit = int(np.clip(round(float(np.median(best_iters)) * 1.15), p["min_iter"], p["n_estimators"]))
    else:
        inner_oof = None
        n_refit = int(p["n_estimators"])

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    tr_df, va_df = _augment_payer_df(tr_df, va_df, pipe, mode, p)
    if mode == "linear_resid":
        tr_df, va_df = _clip_numeric_to_train(tr_df, va_df, pipe.num_cols_)
    target_tr, w_tr, mult_tr, mult_va, base_tr, base_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, p["alpha"], p["tweedie_variance_power"]
    )

    tr_preds, va_preds, saved = [], [], []
    for s_idx in range(p["n_seeds"]):
        model = make_lgb(n_refit, seed + 1000 + s_idx, for_es=False)
        model.fit(tr_df, target_tr, sample_weight=w_tr)
        tr_preds.append(_post_euro(model.predict(tr_df), mult_tr, base_tr, X_raw_tr))
        va_preds.append(_post_euro(model.predict(va_df), mult_va, base_va, X_raw_va))
        if return_models:
            saved.append(model)

    pred_va = check_predictions(np.mean(va_preds, axis=0), len(X_raw_va))
    info = {
        "train_rmse": rmse(y_tr, np.mean(tr_preds, axis=0)),
        "inner_val_rmse": None if inner_oof is None else rmse(y_tr, inner_oof),
        "best_iter_mean": float(n_refit),
    }
    return pred_va, inner_oof, info, (saved if return_models else None)


# ---------------------------------------------------------------------------
# 3. CatBoost Family (native Ordered TS, strictly nested inner-CV ES if >0)
# ---------------------------------------------------------------------------

def _fit_cat_es(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    seed_everything(seed)
    p = {
        "mode": "tweedie",  # "tweedie" | "payer_ratio" | "resid_rmse" | "resid_wls" | "nightly_resid_wls"
        "tw_p": 1.6,
        "alpha": 0.30,
        "grow_policy": "SymmetricTree",
        "depth": 4,
        "max_leaves": 12,
        "min_data_in_leaf": 15,
        "iterations": 3400,
        "min_iter": 1200,
        "learning_rate": 0.025,
        "l2_leaf_reg": 5.0,
        "random_strength": 1.2,
        "rsm": 1.0,
        "subsample": 0.80,
        "early_stopping_rounds": 150,
        "n_seeds": 3,
        **cfg.params,
    }
    mode = p["mode"]
    is_mse_mode = mode in ("resid_rmse", "resid_wls", "nightly_resid_wls")
    loss_fn = "RMSE" if is_mse_mode else f"Tweedie:variance_power={p['tw_p']}"
    disagrees_fb = bool(p.get("disagrees_fallback", False))

    def _post_euro(pred_scaled: np.ndarray, mult: np.ndarray, base: np.ndarray | None, X_raw: pd.DataFrame) -> np.ndarray:
        eur = _to_euro(pred_scaled, mult, base)
        if disagrees_fb and base is not None:
            eur = np.where(_disagree_mask(X_raw), np.maximum(base, 0.0), eur)
        return eur

    def make_cat(iters: int, rs: int) -> CatBoostRegressor:
        kw = dict(
            loss_function=loss_fn,
            eval_metric="RMSE",
            iterations=iters,
            learning_rate=p["learning_rate"],
            l2_leaf_reg=p["l2_leaf_reg"],
            random_strength=p["random_strength"],
            rsm=p["rsm"],
            subsample=p["subsample"],
            grow_policy=p["grow_policy"],
            random_seed=rs,
            thread_count=int(os.environ.get("ETR_N_JOBS", "4")),
            verbose=0,
            allow_writing_files=False,
        )
        if p["grow_policy"] == "Lossguide":
            kw["max_leaves"] = p["max_leaves"]
            kw["min_data_in_leaf"] = p["min_data_in_leaf"]
        elif p["grow_policy"] == "Depthwise":
            kw["depth"] = p["depth"]
            kw["min_data_in_leaf"] = p["min_data_in_leaf"]
        else:
            kw["depth"] = p["depth"]
        return CatBoostRegressor(**kw)

    if cfg.n_inner_folds > 0:
        groups = make_groups(X_raw_tr)
        inner_oof = np.empty(len(y_tr), dtype=float)
        best_iters = []
        for f_in, (itr, iva) in enumerate(grouped_folds(groups, 0, n_folds=cfg.n_inner_folds)):
            in_tr_df, in_va_df, in_pipe = get_cached_fold_features(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva],
                blocks=cfg.blocks, apply_clean=cfg.apply_clean,
                native_na_applicable=cfg.native_na_applicable,
                duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
                cat_as_str=True, drop_prior_cols=cfg.drop_prior_cols,
                n_cv_folds=4,
            )
            in_tr_df, in_va_df = _augment_payer_df(in_tr_df, in_va_df, in_pipe, mode, p)
            t_in_tr, w_in_tr, _, mult_in_va, _, base_in_va = _resolve_target_setup(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva], in_pipe, cfg, mode, p["alpha"], p["tw_p"]
            )
            y_in_va_scaled = (y_tr[iva] - (0.0 if base_in_va is None else base_in_va)) / mult_in_va
            pool_in_tr = Pool(in_tr_df, t_in_tr, cat_features=in_pipe.cat_cols_, weight=w_in_tr)
            pool_in_va = Pool(in_va_df, y_in_va_scaled, cat_features=in_pipe.cat_cols_, weight=mult_in_va ** 2)
            m_es = make_cat(p["iterations"], seed + 100 * f_in)
            m_es.fit(pool_in_tr, eval_set=pool_in_va, use_best_model=True, early_stopping_rounds=p["early_stopping_rounds"])
            best_raw = m_es.get_best_iteration()
            best_it = int(best_raw) + 1 if best_raw is not None and best_raw >= 0 else p["iterations"]
            best_iters.append(best_it)
            inner_oof[iva] = _post_euro(m_es.predict(pool_in_va), mult_in_va, base_in_va, X_raw_tr.iloc[iva])

        n_refit = int(np.clip(round(float(np.median(best_iters)) * 1.15), p["min_iter"], p["iterations"]))
    else:
        inner_oof = None
        n_refit = int(p["iterations"])

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=True, drop_prior_cols=cfg.drop_prior_cols,
        n_cv_folds=5,
    )
    tr_df, va_df = _augment_payer_df(tr_df, va_df, pipe, mode, p)
    target_tr, w_tr, mult_tr, mult_va, base_tr, base_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, p["alpha"], p["tw_p"]
    )
    pool_tr = Pool(tr_df, target_tr, cat_features=pipe.cat_cols_, weight=w_tr)
    pool_va = Pool(va_df, cat_features=pipe.cat_cols_)

    tr_preds, va_preds, saved = [], [], []
    for s_idx in range(p["n_seeds"]):
        model = make_cat(n_refit, seed + 1000 + s_idx)
        model.fit(pool_tr)
        tr_preds.append(_post_euro(model.predict(pool_tr), mult_tr, base_tr, X_raw_tr))
        va_preds.append(_post_euro(model.predict(pool_va), mult_va, base_va, X_raw_va))
        if return_models:
            saved.append(model)

    pred_va = check_predictions(np.mean(va_preds, axis=0), len(X_raw_va))
    info = {
        "train_rmse": rmse(y_tr, np.mean(tr_preds, axis=0)),
        "inner_val_rmse": None if inner_oof is None else rmse(y_tr, inner_oof),
        "best_iter_mean": float(n_refit),
    }
    return pred_va, inner_oof, info, (saved if return_models else None)


# ---------------------------------------------------------------------------
# 4. GPU XGBoost Family (strictly nested inner-CV ES calibration -> 100% refit)
# ---------------------------------------------------------------------------

def _fit_xgb_es_gpu(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    seed_everything(seed)
    p = {
        "mode": "tweedie",  # "tweedie" | "payer_ratio" | "resid_rmse" | "resid_wls" | "nightly_resid_wls"
        "tweedie_variance_power": 1.5,
        "alpha": 0.20,
        "n_estimators": 3200,
        "min_iter": 550,
        "learning_rate": 0.015,
        "max_depth": 4,
        "min_child_weight": 2.5,
        "gamma": 0.1,
        "reg_lambda": 16.0,
        "reg_alpha": 0.5,
        "subsample": 0.70,
        "colsample_bytree": 0.50,
        "colsample_bynode": 0.45,
        "early_stopping_rounds": 150,
        "n_seeds": 5,
        **cfg.params,
    }
    mode = p["mode"]
    is_mse_mode = mode in ("resid_rmse", "resid_wls", "nightly_resid_wls")
    obj = p.get("objective", "reg:squarederror" if is_mse_mode else "reg:tweedie")
    disagrees_fb = bool(p.get("disagrees_fallback", False))
    disagrees_ex_et = bool(p.get("disagrees_exclude_etapas", False))
    drop_hte = bool(p.get("drop_hte", False))
    device = "cuda" if p.get("use_gpu", True) else "cpu"

    def _post_euro(pred_scaled: np.ndarray, mult: np.ndarray, base: np.ndarray | None, X_raw: pd.DataFrame) -> np.ndarray:
        eur = _to_euro(pred_scaled, mult, base)
        if disagrees_fb and base is not None:
            eur = np.where(_disagree_mask(X_raw, exclude_etapas=disagrees_ex_et), np.maximum(base, 0.0), eur)
        return eur

    def make_xgb(n_est: int, rs: int, eval_fn=None, es_rounds=None) -> XGBRegressor:
        kw = dict(
            objective=obj,
            n_estimators=n_est,
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            min_child_weight=p["min_child_weight"],
            gamma=p["gamma"],
            reg_lambda=p["reg_lambda"],
            reg_alpha=p["reg_alpha"],
            subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"],
            colsample_bynode=p["colsample_bynode"],
            tree_method="hist",
            enable_categorical=True,
            device=device,
            random_state=rs,
        )
        if "max_cat_to_onehot" in p:
            kw["max_cat_to_onehot"] = int(p["max_cat_to_onehot"])
        if "max_cat_threshold" in p:
            kw["max_cat_threshold"] = int(p["max_cat_threshold"])
        if obj == "reg:tweedie":
            kw["tweedie_variance_power"] = p["tweedie_variance_power"]
        elif obj == "reg:pseudohubererror":
            kw["huber_slope"] = float(p.get("huber_slope", 110.0))
        if eval_fn is not None and es_rounds is not None:
            kw["eval_metric"] = eval_fn
            kw["early_stopping_rounds"] = es_rounds
        return XGBRegressor(**kw)

    if cfg.n_inner_folds > 0:
        groups = make_groups(X_raw_tr)
        inner_oof = np.empty(len(y_tr), dtype=float)
        best_iters = []
        for f_in, (itr, iva) in enumerate(grouped_folds(groups, 0, n_folds=cfg.n_inner_folds)):
            in_tr_df, in_va_df, in_pipe = get_cached_fold_features(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva],
                blocks=cfg.blocks, apply_clean=cfg.apply_clean,
                native_na_applicable=cfg.native_na_applicable,
                duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
                cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
                drop_hte=drop_hte, n_cv_folds=4,
            )
            in_tr_df, in_va_df = _augment_payer_df(in_tr_df, in_va_df, in_pipe, mode, p)
            t_in_tr, w_in_tr, _, mult_in_va, _, base_in_va = _resolve_target_setup(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva], in_pipe, cfg,
                mode, p["alpha"], p["tweedie_variance_power"],
            )
            y_in_va_scaled = (y_tr[iva] - (0.0 if base_in_va is None else base_in_va)) / mult_in_va
            eval_fn = _make_xgb_euro_metric(y_tr[iva], mult_in_va, base_in_va)
            m_es = make_xgb(p["n_estimators"], seed + 100 * f_in, eval_fn=eval_fn, es_rounds=p["early_stopping_rounds"])
            m_es.fit(
                in_tr_df, t_in_tr, sample_weight=w_in_tr,
                eval_set=[(in_va_df, y_in_va_scaled)],
                sample_weight_eval_set=[np.ones(len(iva), dtype=float)],
                verbose=False,
            )
            best_it = int(m_es.best_iteration + 1) if getattr(m_es, "best_iteration", None) is not None else p["n_estimators"]
            best_iters.append(best_it)
            m_es.set_params(device="cpu")
            inner_oof[iva] = _post_euro(m_es.predict(in_va_df), mult_in_va, base_in_va, X_raw_tr.iloc[iva])

        n_refit = int(np.clip(round(float(np.median(best_iters)) * 1.15), p["min_iter"], p["n_estimators"]))
    else:
        inner_oof = None
        n_refit = int(p["n_estimators"])

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    tr_df, va_df = _augment_payer_df(tr_df, va_df, pipe, mode, p)
    target_tr, w_tr, mult_tr, mult_va, base_tr, base_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, p["alpha"], p["tweedie_variance_power"]
    )

    tr_preds, va_preds, saved = [], [], []
    for s_idx in range(p["n_seeds"]):
        model = make_xgb(n_refit, seed + 1000 + 100 * s_idx)
        model.fit(tr_df, target_tr, sample_weight=w_tr, verbose=False)
        model.set_params(device="cpu")
        tr_preds.append(_post_euro(model.predict(tr_df), mult_tr, base_tr, X_raw_tr))
        va_preds.append(_post_euro(model.predict(va_df), mult_va, base_va, X_raw_va))
        if return_models:
            saved.append(model)

    pred_va = check_predictions(np.mean(va_preds, axis=0), len(X_raw_va))
    info = {
        "train_rmse": rmse(y_tr, np.mean(tr_preds, axis=0)),
        "inner_val_rmse": None if inner_oof is None else rmse(y_tr, inner_oof),
        "best_iter_mean": float(n_refit),
    }
    return pred_va, inner_oof, info, (saved if return_models else None)


# ---------------------------------------------------------------------------
# 5. Non-Boosting Dense Matrix Helpers (strictly fit on train slice only)
# ---------------------------------------------------------------------------

def _prep_dense_ohe(tr_df: pd.DataFrame, va_df: pd.DataFrame, pipe: FeaturePipeline, min_freq: int = 5):
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, sparse_output=False)
    Z_tr = ohe.fit_transform(tr_df[pipe.cat_cols_].astype(object).fillna("NA"))
    Z_va = ohe.transform(va_df[pipe.cat_cols_].astype(object).fillna("NA"))

    N_tr = tr_df[pipe.num_cols_].to_numpy(float)
    N_va = va_df[pipe.num_cols_].to_numpy(float)
    # Missingness flags (INGR_NO_CONTESTA, IS_ABROAD, ACTI_BLOCK_STATE, etc.) preserve meaning alongside median fill
    med = np.where(np.isfinite(m := np.nanmedian(N_tr, axis=0)), m, 0.0)
    N_tr_c = np.where(np.isfinite(N_tr), N_tr, med)
    N_va_c = np.where(np.isfinite(N_va), N_va, med)
    return N_tr_c, N_va_c, Z_tr, Z_va


# ---------------------------------------------------------------------------
# 6. Bagged Forest Families (ExtraTrees & RandomForest, zero-boosting)
# ---------------------------------------------------------------------------

def _fit_bagged_forest(
    X_raw_tr,
    y_tr,
    X_raw_va,
    cfg: ModelConfig,
    seed: int,
    return_models: bool,
    forest_cls,
    default_params: dict,
):
    seed_everything(seed)
    p = {**default_params, **cfg.params}
    mode = p.get("mode", "tweedie")
    drop_hte = bool(p.get("drop_hte", False))

    def run_forest(in_tr_raw, in_y_tr, in_va_raw, in_tr_df, in_va_df, in_pipe, rs: int):
        N_tr, N_va, Z_tr, Z_va = _prep_dense_ohe(in_tr_df, in_va_df, in_pipe, min_freq=p["min_frequency"])
        target_tr, w_tr, s_tr, s_va, c_tr, c_va = _resolve_target_setup(
            in_tr_raw, in_y_tr, in_va_raw, in_pipe, cfg, mode, 0.0
        )
        X_mat_tr = np.hstack([N_tr, Z_tr])
        X_mat_va = np.hstack([N_va, Z_va])
        m = forest_cls(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            random_state=rs,
            n_jobs=6,
        )
        m.fit(X_mat_tr, target_tr, sample_weight=w_tr)
        return _to_euro(m.predict(X_mat_tr), s_tr, c_tr), _to_euro(m.predict(X_mat_va), s_va, c_va), m

    if cfg.n_inner_folds > 0:
        groups = make_groups(X_raw_tr)
        inner_oof = np.empty(len(y_tr), dtype=float)
        for f_in, (itr, iva) in enumerate(grouped_folds(groups, 0, n_folds=cfg.n_inner_folds)):
            in_tr_df, in_va_df, in_pipe = get_cached_fold_features(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva],
                blocks=cfg.blocks, apply_clean=cfg.apply_clean,
                native_na_applicable=cfg.native_na_applicable,
                duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
                cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
                drop_hte=drop_hte, n_cv_folds=4,
            )
            _, p_va_in, _ = run_forest(X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva], in_tr_df, in_va_df, in_pipe, seed + f_in)
            inner_oof[iva] = p_va_in
    else:
        inner_oof = None

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    tr_pred, p_va, full_model = run_forest(X_raw_tr, y_tr, X_raw_va, tr_df, va_df, pipe, seed + 1000)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {
        "train_rmse": rmse(y_tr, tr_pred),
        "inner_val_rmse": None if inner_oof is None else rmse(y_tr, inner_oof),
        "best_iter_mean": None,
    }
    return pred_va, inner_oof, info, (full_model if return_models else None)


def _fit_et_resid(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    return _fit_bagged_forest(
        X_raw_tr, y_tr, X_raw_va, cfg, seed, return_models, ExtraTreesRegressor,
        {"mode": "resid_rmse", "n_estimators": 500, "max_depth": 14, "min_samples_leaf": 8, "max_features": 0.45, "min_frequency": 5},
    )


def _fit_et_pow25(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    return _fit_bagged_forest(
        X_raw_tr, y_tr, X_raw_va, cfg, seed, return_models, ExtraTreesRegressor,
        {"mode": "tweedie", "n_estimators": 600, "max_depth": None, "min_samples_leaf": 4, "max_features": 0.45, "min_frequency": 5},
    )


def _fit_rf_pow25(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    return _fit_bagged_forest(
        X_raw_tr, y_tr, X_raw_va, cfg, seed, return_models, RandomForestRegressor,
        {"mode": "tweedie", "n_estimators": 600, "max_depth": None, "min_samples_leaf": 4, "max_features": 0.33, "min_frequency": 5},
    )


# ---------------------------------------------------------------------------
# 7. Support Vector Regression (SVR) & KNN Residual Models
# ---------------------------------------------------------------------------


def _fit_kernel_nystroem(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    seed_everything(seed)
    p = {"mode": "resid_rmse", "n_components": 400, "gamma": 0.015, "alpha": 80.0, "min_frequency": 5, **cfg.params}
    mode = p["mode"]

    def run_kern(in_tr_raw, in_y_tr, in_va_raw, in_tr_df, in_va_df, in_pipe, rs: int):
        N_tr, N_va, Z_tr, Z_va = _prep_dense_ohe(in_tr_df, in_va_df, in_pipe, min_freq=p["min_frequency"])
        target_tr, w_tr, s_tr, s_va, c_tr, c_va = _resolve_target_setup(
            in_tr_raw, in_y_tr, in_va_raw, in_pipe, cfg, mode, 0.0
        )
        sc = StandardScaler()
        N_tr_s = np.clip(sc.fit_transform(N_tr), -6.0, 6.0)
        N_va_s = np.clip(sc.transform(N_va), -6.0, 6.0)
        X_all_tr = np.hstack([N_tr_s, Z_tr * 0.5])
        X_all_va = np.hstack([N_va_s, Z_va * 0.5])

        spline = SplineTransformer(n_knots=6, degree=3, include_bias=False)
        sp_cols = min(10, N_tr_s.shape[1])
        S_tr = spline.fit_transform(N_tr_s[:, :sp_cols])
        S_va = spline.transform(N_va_s[:, :sp_cols])

        nys = Nystroem(kernel="rbf", gamma=p["gamma"], n_components=p["n_components"], random_state=rs)
        K_tr = nys.fit_transform(X_all_tr)
        K_va = nys.transform(X_all_va)

        feat_tr = np.hstack([K_tr, S_tr, N_tr_s])
        feat_va = np.hstack([K_va, S_va, N_va_s])
        reg = Ridge(alpha=p["alpha"]).fit(feat_tr, target_tr, sample_weight=w_tr)
        return _to_euro(reg.predict(feat_tr), s_tr, c_tr), _to_euro(reg.predict(feat_va), s_va, c_va), reg

    if cfg.n_inner_folds > 0:
        groups = make_groups(X_raw_tr)
        inner_oof = np.empty(len(y_tr), dtype=float)
        for f_in, (itr, iva) in enumerate(grouped_folds(groups, 0, n_folds=cfg.n_inner_folds)):
            in_tr_df, in_va_df, in_pipe = get_cached_fold_features(
                X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva],
                blocks=cfg.blocks, apply_clean=cfg.apply_clean,
                native_na_applicable=cfg.native_na_applicable,
                duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
                cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
                n_cv_folds=4,
            )
            _, p_va_in, _ = run_kern(X_raw_tr.iloc[itr], y_tr[itr], X_raw_tr.iloc[iva], in_tr_df, in_va_df, in_pipe, seed + f_in)
            inner_oof[iva] = p_va_in
    else:
        inner_oof = None

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        n_cv_folds=5,
    )
    tr_pred, p_va, reg = run_kern(X_raw_tr, y_tr, X_raw_va, tr_df, va_df, pipe, seed)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {
        "train_rmse": rmse(y_tr, tr_pred),
        "inner_val_rmse": None if inner_oof is None else rmse(y_tr, inner_oof),
        "best_iter_mean": None,
    }
    return pred_va, inner_oof, info, (reg if return_models else None)


def _fit_multikernel_spline(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    """Multi-scale RBF + Laplacian Nystroem + Cubic Spline Ridge over prior residual."""
    seed_everything(seed)
    p = {
        "mode": "resid_wls",
        "gamma_wls": 0.50,
        "alpha": 160.0,
        "n_components": 350,
        "min_frequency": 5,
        **cfg.params,
    }
    mode = p["mode"]
    disagrees_fb = bool(p.get("disagrees_fallback", False))

    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        n_cv_folds=5,
    )
    N_tr, N_va, Z_tr, Z_va = _prep_dense_ohe(tr_df, va_df, pipe, min_freq=p["min_frequency"])
    target_tr, w_tr, s_tr, s_va, c_tr, c_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, 0.0
    )
    sc = StandardScaler()
    N_tr_s = np.clip(sc.fit_transform(N_tr), -6.0, 6.0)
    N_va_s = np.clip(sc.transform(N_va), -6.0, 6.0)
    X_all_tr = np.hstack([N_tr_s, Z_tr * 0.5])
    X_all_va = np.hstack([N_va_s, Z_va * 0.5])

    spline = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    sp_cols = min(14, N_tr_s.shape[1])
    S_tr = spline.fit_transform(N_tr_s[:, :sp_cols])
    S_va = spline.transform(N_va_s[:, :sp_cols])

    k_tr_list, k_va_list = [], []
    for idx_k, (kern, gam) in enumerate((("rbf", 0.008), ("rbf", 0.030), ("laplacian", 0.012))):
        nys = Nystroem(kernel=kern, gamma=gam, n_components=p["n_components"], random_state=seed + 17 * idx_k)
        k_tr_list.append(nys.fit_transform(X_all_tr))
        k_va_list.append(nys.transform(X_all_va))

    feat_tr = np.hstack([*k_tr_list, S_tr, N_tr_s])
    feat_va = np.hstack([*k_va_list, S_va, N_va_s])
    reg = Ridge(alpha=p["alpha"]).fit(feat_tr, target_tr, sample_weight=w_tr)
    p_tr = _to_euro(reg.predict(feat_tr), s_tr, c_tr)
    p_va = _to_euro(reg.predict(feat_va), s_va, c_va)
    if disagrees_fb and c_tr is not None and c_va is not None:
        p_tr = np.where(_disagree_mask(X_raw_tr), np.maximum(c_tr, 0.0), p_tr)
        p_va = np.where(_disagree_mask(X_raw_va), np.maximum(c_va, 0.0), p_va)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {"train_rmse": rmse(y_tr, p_tr), "inner_val_rmse": None, "best_iter_mean": None}
    return pred_va, None, info, (reg if return_models else None)


def _fit_svr_resid(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    """Smooth RBF Support Vector Regression over prior residual."""
    seed_everything(seed)
    p = {"mode": "resid_rmse", "C": 120.0, "epsilon": 8.0, "gamma": "scale", "min_frequency": 5, **cfg.params}
    mode = p["mode"]
    drop_hte = bool(p.get("drop_hte", False))
    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    N_tr, N_va, Z_tr, Z_va = _prep_dense_ohe(tr_df, va_df, pipe, min_freq=p["min_frequency"])
    target_tr, w_tr, s_tr, s_va, c_tr, c_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, 0.0
    )
    sc = StandardScaler()
    N_tr_s = np.clip(sc.fit_transform(N_tr), -6.0, 6.0)
    N_va_s = np.clip(sc.transform(N_va), -6.0, 6.0)
    X_tr_m = np.hstack([N_tr_s, Z_tr * 0.5])
    X_va_m = np.hstack([N_va_s, Z_va * 0.5])

    svr = SVR(kernel="rbf", C=p["C"], epsilon=p["epsilon"], gamma=p["gamma"])
    svr.fit(X_tr_m, target_tr, sample_weight=w_tr)
    p_tr = _to_euro(svr.predict(X_tr_m), s_tr, c_tr)
    p_va = _to_euro(svr.predict(X_va_m), s_va, c_va)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {"train_rmse": rmse(y_tr, p_tr), "inner_val_rmse": None, "best_iter_mean": None}
    return pred_va, None, info, (svr if return_models else None)


def _fit_knn_prior_resid(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    """Pure textbook course K=45 distance-weighted KNN residual corrector over linear/GLM prior."""
    seed_everything(seed)
    p = {"k": 45, "shrink": 0.50, "dist_smooth": 0.25, "mode": "resid_rmse", **cfg.params}
    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=True, n_cv_folds=5,
    )
    _ = (tr_df, va_df)
    if p["mode"] == "nightly_resid_wls":
        c_tr = pipe.nightly_full_oof_tr_ if pipe.nightly_full_oof_tr_ is not None else pipe.nightly_oof_tr_
        c_va = pipe.nightly_full_pred_va_ if pipe.nightly_full_pred_va_ is not None else pipe.nightly_pred_va_
    else:
        c_tr, c_va = pipe.prior_oof_tr_, pipe.prior_pred_va_
    assert c_tr is not None and c_va is not None, "knn_prior_resid requires 'priors' in blocks"
    knn = GroupedKNNPriorResidual(k=int(p["k"]), duration_mode=cfg.duration_mode, dist_smooth=float(p["dist_smooth"]))
    k_tr, k_va = knn.fit_transform_pair(X_raw_tr, y_tr, c_tr, X_raw_va, n_folds=5)
    s_tr = duration_scale(X_raw_tr, cfg.duration_mode)
    s_va = duration_scale(X_raw_va, cfg.duration_mode)
    shrink = float(p["shrink"])
    p_tr = np.maximum(c_tr + s_tr * shrink * k_tr["OOF_KNN_RESID_K45"].to_numpy(float), 0.0)
    p_va = np.maximum(c_va + s_va * shrink * k_va["OOF_KNN_RESID_K45"].to_numpy(float), 0.0)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {"train_rmse": rmse(y_tr, p_tr), "inner_val_rmse": None, "best_iter_mean": None}
    return pred_va, None, info, (knn if return_models else None)


def _append_smooth_numeric(df_x: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
    out = df_x.copy()
    n = np.maximum(pd.to_numeric(df_raw["NPERNOC"], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    out["N_LOG1P"] = np.log1p(n)
    out["N_SQRT"] = np.sqrt(n + 5.0)
    out["N_POW25"] = (n + 3.0) ** 0.25
    out["EDAD_LOG"] = np.log1p(np.maximum(pd.to_numeric(df_raw["EDAD"], errors="coerce").fillna(40.0).to_numpy(float), 0.0))
    out["MIEMV_LOG"] = np.log1p(np.maximum(pd.to_numeric(df_raw["MIEMV"], errors="coerce").fillna(1.0).to_numpy(float), 1.0))
    return out


def _kernel_numeric(train, valid, scale):
    """Fit on finite training features and apply the same bounded numeric transform to both splits."""
    sc = StandardScaler()
    a = np.clip(sc.fit_transform(train), -5.0, 5.0)
    b = np.clip(sc.transform(valid), -5.0, 5.0)
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("asinh_scale must be positive and finite")
        # A rare indicator can dominate a squared dot product even after standardization.
        a = scale * np.arcsinh(a / scale)
        b = scale * np.arcsinh(b / scale)
    return sc, a, b


def _fit_svr_v31(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    """Feature-importance-weighted Poly-2/RBF Support Vector Regression (MEMDA-SVM.pdf) on WLS prior residuals."""
    seed_everything(seed)
    p = {
        "mode": "resid_wls",
        "kernel": "poly",
        "degree": 2,
        "C": 35.0,
        "epsilon": 4.0,
        "gamma": "scale",
        "coef0": 0.50,
        "gamma_wls": 0.95,
        "imp_type": "gain",
        "imp_beta": 0.50,
        "min_frequency": 10,
        "rare_min_freq": 10,
        "ohe_scale": 0.65,
        "hard_weight_boost": 0.0,
        "pred_floor": 0.0,
        "drop_hte": True,
        "estimator": "svr",  # "svr" | "krr" (L2-loss Least-Squares SVM via KernelRidge)
        "krr_alpha": 3.0,
        "rbf_gamma_mult": 0.35,
        **cfg.params,
    }
    mode = p["mode"]
    drop_hte = bool(p["drop_hte"])
    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    tr_df = _append_smooth_numeric(tr_df, X_raw_tr)
    va_df = _append_smooth_numeric(va_df, X_raw_va)

    cat_src = ["ALOJA_CHANNEL_V3" if (c == "ALOJA_CHANNEL_V2" and "ALOJA_CHANNEL_V3" in tr_df.columns) else c for c in SVR_KEY_CATS_V31]
    num_cols = [c for c in tr_df.columns if pd.api.types.is_numeric_dtype(tr_df[c])]
    cat_cols = [c for c in cat_src if c in tr_df.columns]
    N_tr = tr_df[num_cols].to_numpy(float)
    N_va = va_df[num_cols].to_numpy(float)
    med = np.where(np.isfinite(m := np.nanmedian(N_tr, axis=0)), m, 0.0)
    N_tr = np.where(np.isfinite(N_tr), N_tr, med)
    N_va = np.where(np.isfinite(N_va), N_va, med)

    sc, N_tr_s, N_va_s = _kernel_numeric(N_tr, N_va, p.get("asinh_scale"))
    rare_mf = int(p["rare_min_freq"])
    base_mf = int(p["min_frequency"])
    rare_cats = {"TRANSPRIN", "ALOJAPRIN", "MOTIV", "ALOJA_CHANNEL_V2", "ALOJA_CHANNEL_V3"}
    if rare_mf < base_mf:
        c_key = [c for c in cat_cols if c in rare_cats]
        c_rest = [c for c in cat_cols if c not in rare_cats]
        o_key = OneHotEncoder(handle_unknown="ignore", min_frequency=rare_mf, sparse_output=False)
        o_rest = OneHotEncoder(handle_unknown="ignore", min_frequency=base_mf, sparse_output=False)
        Z_tr = np.hstack([o_key.fit_transform(tr_df[c_key].astype(object).fillna("NA")), o_rest.fit_transform(tr_df[c_rest].astype(object).fillna("NA"))])
        Z_va = np.hstack([o_key.transform(va_df[c_key].astype(object).fillna("NA")), o_rest.transform(va_df[c_rest].astype(object).fillna("NA"))])
        ohe = (o_key, o_rest)
    else:
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=base_mf, sparse_output=False)
        Z_tr = ohe.fit_transform(tr_df[cat_cols].astype(object).fillna("NA"))
        Z_va = ohe.transform(va_df[cat_cols].astype(object).fillna("NA"))
    X_tr_m = np.hstack([N_tr_s, Z_tr * float(p["ohe_scale"])])
    X_va_m = np.hstack([N_va_s, Z_va * float(p["ohe_scale"])])

    target_tr, w_tr, s_tr, s_va, c_tr, c_va = _resolve_target_setup(
        X_raw_tr, y_tr, X_raw_va, pipe, cfg, mode, 0.0
    )
    assert c_tr is not None and c_va is not None

    # Fold-internal supervised metric scaling (Huber LGBM gain or exact C++ TreeSHAP -> kernel weights)
    s_imp = duration_scale(X_raw_tr, cfg.duration_mode)
    w_imp = (s_imp ** 2) * ((np.clip(pipe.prior_oof_tr_, 50.0, 6000.0) / 500.0) ** (-0.95))
    w_imp /= w_imp.mean()
    m_imp = LGBMRegressor(
        objective="huber", alpha=80.0, n_estimators=220, learning_rate=0.04,
        max_depth=4, num_leaves=12, min_child_samples=20, colsample_bytree=0.55,
        random_state=seed, n_jobs=2, verbose=-1,
    ).fit(X_tr_m, (y_tr - pipe.prior_oof_tr_) / s_imp, sample_weight=w_imp)
    imp_type = str(p["imp_type"])
    g_gain = m_imp.booster_.feature_importance(importance_type="gain").astype(float)
    g_gain = (g_gain + g_gain.mean() * 0.04) / max(g_gain.mean(), 1e-12)
    if imp_type == "gain":
        g = g_gain
    else:
        contrib = m_imp.predict(X_tr_m, pred_contrib=True)[:, :-1]
        if imp_type == "shap_unw":
            g_s = np.abs(contrib).mean(axis=0)
        else:
            g_s = np.average(np.abs(contrib), axis=0, weights=w_imp)
        g_s = (g_s + g_s.mean() * 0.04) / max(g_s.mean(), 1e-12)
        g = g_s if imp_type in ("shap", "shap_unw") else (0.5 * g_gain + 0.5 * g_s)
    sw = np.clip(g ** float(p["imp_beta"]), 0.15, 3.5)

    hw_boost = float(p["hard_weight_boost"])
    if hw_boost > 0.0:
        hard = (
            (~X_raw_tr["PAISDEST"].isin(["España", "Resto de Europa"]))
            | (X_raw_tr["GASTO_BIENDUR"] == "Sí")
            | (X_raw_tr["TRANSPRIN"] == "Crucero")
        ).to_numpy(float)
        w_tr = w_tr * (1.0 + hw_boost * hard)
        w_tr = w_tr / max(float(w_tr.mean()), 1e-12)

    X_tr_u, X_va_u = X_tr_m * sw, X_va_m * sw
    if str(p["estimator"]) == "krr":
        gam_sc = 1.0 / max(X_tr_u.shape[1] * float(X_tr_u.var()), 1e-12)
        if p["kernel"] == "rbf":
            gam_val = gam_sc * float(p["rbf_gamma_mult"])
            svr = KernelRidge(alpha=float(p["krr_alpha"]), kernel="rbf", gamma=gam_val)
        else:
            svr = KernelRidge(
                alpha=float(p["krr_alpha"]), kernel=p["kernel"], degree=int(p["degree"]),
                gamma=gam_sc, coef0=float(p["coef0"]),
            )
    else:
        svr = SVR(
            kernel=p["kernel"], degree=int(p["degree"]), C=float(p["C"]),
            epsilon=float(p["epsilon"]), gamma=p["gamma"], coef0=float(p["coef0"]),
            cache_size=500,
        )
    svr.fit(X_tr_u, target_tr, sample_weight=w_tr)
    floor = float(p["pred_floor"])
    share = float(p.get("residual_share", 1.0))
    if not 0 <= share <= 1:
        raise ValueError("residual_share must be between 0 and 1")
    p_tr = np.maximum(_to_euro(svr.predict(X_tr_u), share * s_tr, c_tr), floor)
    p_va = np.maximum(_to_euro(svr.predict(X_va_u), share * s_va, c_va), floor)
    pred_va = check_predictions(p_va, len(X_raw_va))
    info = {"train_rmse": rmse(y_tr, p_tr), "inner_val_rmse": None, "best_iter_mean": None}
    saved = {"svr": svr, "sc": sc, "ohe": ohe, "sw": sw, "med": med, "num_cols": num_cols, "cat_cols": cat_cols} if return_models else None
    return pred_va, None, info, saved


def _fit_rf_leaf_knn(X_raw_tr, y_tr, X_raw_va, cfg: ModelConfig, seed: int, return_models: bool):
    """Random Forest Leaf-Proximity KNN (RF-Summary.pdf + MEMDA-Clase 7-KNN.pdf)."""
    seed_everything(seed)
    p = {
        "pred_mode": "rate",  # "rate" | "resid"
        "k": 25,
        "power": 3.0,
        "n_estimators": 500,
        "max_depth": 13,
        "min_samples_leaf": 5,
        "max_features": 0.35,
        "min_frequency": 10,
        "drop_hte": False,
        "cat_subset": "compact",  # "compact" | "svr_v31"
        **cfg.params,
    }
    drop_hte = bool(p["drop_hte"])
    tr_df, va_df, pipe = get_cached_fold_features(
        X_raw_tr, y_tr, X_raw_va,
        blocks=cfg.blocks, apply_clean=cfg.apply_clean,
        native_na_applicable=cfg.native_na_applicable,
        duration_mode=cfg.duration_mode, prior_slope_mode=cfg.prior_slope_mode,
        cat_as_str=False, drop_prior_cols=cfg.drop_prior_cols,
        drop_hte=drop_hte, n_cv_folds=5,
    )
    if p["cat_subset"] == "svr_v31":
        tr_df = _append_smooth_numeric(tr_df, X_raw_tr)
        va_df = _append_smooth_numeric(va_df, X_raw_va)
        cat_list = SVR_KEY_CATS_V31
    else:
        cat_list = [
            "PAISDEST", "ALOJAPRIN", "TRANSPRIN", "LODGING_REGIME", "PAQUETE", "MOTIV",
            "TIPOVIAJ", "GASTO_ALOJA", "GASTO_TRANS", "GASTO_BAREST", "GASTO_ACT",
            "GASTO_BIENDUR", "GASTO_RESTO", "NESTR_PPAL", "BLOQUE_ETAPAS", "INGR_HOG",
        ]

    num_cols = [c for c in tr_df.columns if pd.api.types.is_numeric_dtype(tr_df[c])]
    if p.get("drop_num_cols"):
        drop_n = set(p["drop_num_cols"])
        num_cols = [c for c in num_cols if c not in drop_n]
    cat_cols = [c for c in cat_list if c in tr_df.columns]
    N_tr, N_va = tr_df[num_cols].to_numpy(float), va_df[num_cols].to_numpy(float)
    med = np.where(np.isfinite(m := np.nanmedian(N_tr, axis=0)), m, 0.0)
    N_tr = np.where(np.isfinite(N_tr), N_tr, med)
    N_va = np.where(np.isfinite(N_va), N_va, med)

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=int(p["min_frequency"]), sparse_output=False)
    X_tr_m = np.hstack([N_tr, ohe.fit_transform(tr_df[cat_cols].astype(object).fillna("NA"))])
    X_va_m = np.hstack([N_va, ohe.transform(va_df[cat_cols].astype(object).fillna("NA"))])

    rf = RandomForestRegressor(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        max_features=float(p["max_features"]),
        random_state=seed,
        n_jobs=int(os.environ.get("ETR_N_JOBS", "4")),
    ).fit(X_tr_m, np.sqrt(y_tr))
    L_tr, L_va = rf.apply(X_tr_m), rf.apply(X_va_m)
    leaf_oh = OneHotEncoder(handle_unknown="ignore")
    B_tr = leaf_oh.fit_transform(L_tr)
    B_va = leaf_oh.transform(L_va)
    sim = (B_va @ B_tr.T).toarray() / float(L_tr.shape[1])

    k = min(int(p["k"]), len(y_tr))
    power = float(p["power"])
    idx = np.argpartition(-sim, kth=min(k, len(y_tr) - 1), axis=1)[:, :k]
    rows = np.arange(len(X_raw_va))[:, None]
    wt = np.maximum(sim[rows, idx], 1e-6) ** power
    wt /= wt.sum(axis=1, keepdims=True)

    s_tr = duration_scale(X_raw_tr, cfg.duration_mode)
    s_va = duration_scale(X_raw_va, cfg.duration_mode)
    if p["pred_mode"] == "resid":
        assert pipe.prior_oof_tr_ is not None and pipe.prior_pred_va_ is not None
        res_tr = (y_tr - pipe.prior_oof_tr_) / s_tr
        p_va = np.maximum(pipe.prior_pred_va_ + (wt * res_tr[idx]).sum(axis=1) * s_va, 0.0)
    else:
        p_va = np.maximum((wt * (y_tr / s_tr)[idx]).sum(axis=1) * s_va, 0.0)

    pred_va = check_predictions(p_va, len(X_raw_va))
    tr_est = np.maximum(rf.predict(X_tr_m), 0.0) ** 2
    info = {"train_rmse": rmse(y_tr, tr_est), "inner_val_rmse": None, "best_iter_mean": None}
    saved = {"rf": rf, "ohe": ohe, "leaf_oh": leaf_oh, "B_tr": B_tr, "med": med} if return_models else None
    return pred_va, None, info, saved


MODEL_DISPATCH = {
    "linear_structural": _fit_linear_structural,
    "lgb_es": _fit_lgb_es,
    "cat_es": _fit_cat_es,
    "xgb_es_gpu": _fit_xgb_es_gpu,
    "et_resid": _fit_et_resid,
    "et_pow25": _fit_et_pow25,
    "rf_pow25": _fit_rf_pow25,
    "kernel_nystroem": _fit_kernel_nystroem,
    "multikernel_spline": _fit_multikernel_spline,
    "svr_resid": _fit_svr_resid,
    "svr_v31": _fit_svr_v31,
    "knn_prior_resid": _fit_knn_prior_resid,
    "rf_leaf_knn": _fit_rf_leaf_knn,
}


def fit_predict_fold(
    X_raw_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_raw_va: pd.DataFrame,
    cfg: ModelConfig,
    seed: int = SEED,
    return_models: bool = False,
):
    """Unified fold entry point across all course-aligned model families."""
    return MODEL_DISPATCH[cfg.model_type](X_raw_tr, y_tr, X_raw_va, cfg, seed, return_models)
