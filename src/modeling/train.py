"""Run grouped validation for individual models in the original experiment registry."""

import argparse
import time
import warnings
from dataclasses import asdict

warnings.filterwarnings("ignore", message=".*eval_set.*")

import numpy as np

from src.config import ALL_REPEATS, SEED
from src.preprocessing.features import ALL_BLOCKS, LEGACY_BLOCKS
from src.modeling.models import ModelConfig, fit_predict_fold
from src.modeling.priors import (
    CleanNightlyRidgePrior,
    CompactTreeNightlyPrior,
    PayerPoissonPrior,
)
from src.evaluation.tracking import log_run, save_oof
from src.evaluation.validation import check_predictions, compute_diagnostics, get_dev_split, grouped_folds, rmse


def run_cv_experiment(
    run_id: str,
    stage: str,
    model_family: str,
    cfg: ModelConfig,
    repeats: tuple[int, ...] = (0,),
    save_oof_flag: bool = True,
    notes: str = "",
) -> dict:
    """Run grouped CV on dev rows, log metrics + overfit gap, and cache OOF predictions."""
    t0 = time.time()
    X_dev, y_dev, g_dev = get_dev_split()

    oof_by_repeat: dict[int, np.ndarray] = {}
    train_rmses: list[float] = []
    best_iters: list[float] = []

    for r in repeats:
        oof = np.empty(len(y_dev), dtype=float)
        for f, (tr, va) in enumerate(grouped_folds(g_dev, r)):
            seed = SEED + 1000 * r + 10 * f
            pred_va, _, info, _ = fit_predict_fold(
                X_dev.iloc[tr], y_dev[tr], X_dev.iloc[va], cfg, seed=seed, return_models=False
            )
            oof[va] = check_predictions(pred_va, len(va))
            if info.get("train_rmse") is not None:
                train_rmses.append(float(info["train_rmse"]))
            if info.get("best_iter_mean") is not None:
                best_iters.append(float(info["best_iter_mean"]))
        oof_by_repeat[r] = oof

    elapsed = time.time() - t0
    metrics = compute_diagnostics(
        X_dev, y_dev, oof_by_repeat, g_dev, train_rmses=train_rmses, best_iters=best_iters
    )
    meta = {
        "run_id": run_id,
        "stage": stage,
        "model_family": model_family,
        "config": asdict(cfg),
        "metrics": metrics,
    }
    if save_oof_flag:
        save_oof(run_id, oof_by_repeat, meta=meta)
    log_run(
        run_id=run_id,
        stage=stage,
        model_family=model_family,
        config=asdict(cfg),
        metrics=metrics,
        runtime_s=elapsed,
        notes=notes,
    )
    print(
        f"[{stage}] {run_id:32s} | fam={model_family:14s} | "
        f"train={metrics.get('train_rmse', float('nan')):6.2f} | "
        f"val={metrics['val_rmse']:6.2f} +/- {metrics['fold_sd']:5.2f} | "
        f"gap={metrics.get('overfit_gap', float('nan')):+6.2f} | "
        f"long71={metrics['long71_rmse']:6.2f} | "
        f"iter={metrics.get('best_iter_mean') or 0:5.0f} | ({elapsed:.1f}s)",
        flush=True,
    )
    return metrics


def _eval_standalone_prior(run_id: str, prior_cls, notes: str, **kwargs):
    t0 = time.time()
    X_dev, y_dev, g_dev = get_dev_split()
    oof = np.empty(len(y_dev), dtype=float)
    tr_rmses = []
    for _, (tr, va) in enumerate(grouped_folds(g_dev, 0)):
        m = prior_cls(**kwargs).fit(X_dev.iloc[tr], y_dev[tr])
        oof[va] = m.predict(X_dev.iloc[va])
        tr_rmses.append(rmse(y_dev[tr], m.predict(X_dev.iloc[tr])))
    metrics = compute_diagnostics(X_dev, y_dev, {0: oof}, g_dev, train_rmses=tr_rmses)
    log_run(run_id, "stage2_v21_ablations", prior_cls.__name__, kwargs, metrics, time.time() - t0, notes=notes)
    print(
        f"[stage2_v21] {run_id:32s} | val={metrics['val_rmse']:6.2f} +/- {metrics['fold_sd']:5.2f} | "
        f"gap={metrics.get('overfit_gap', float('nan')):+6.2f} | long71={metrics['long71_rmse']:6.2f} | ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return metrics


def run_v21_stage2_ablations():
    """Stage 2 (v21): Standalone clean prior checks and progressive block ablations (zero --top-k)."""
    _eval_standalone_prior(
        "v21_p1_nightly_sqrt", CleanNightlyRidgePrior,
        "CleanNightlyRidgePrior (alpha=10, sqrt slope)",
        alpha=10.0, slope_mode="sqrt", include_foreign_born=True,
    )
    _eval_standalone_prior(
        "v21_p2_nightly_concave", CleanNightlyRidgePrior,
        "CleanNightlyRidgePrior (alpha=25, concave)",
        alpha=25.0, slope_mode="concave", include_foreign_born=True,
    )
    _eval_standalone_prior(
        "v21_p3_payer_poisson", PayerPoissonPrior,
        "Regularized PayerPoissonPrior (min_frequency=5, domestic-gated dist)",
        alpha=0.004, duration_mode="sqrt", min_frequency=5,
    )
    _eval_standalone_prior(
        "v21_p4_compact_tree_nightly", CompactTreeNightlyPrior,
        "CompactTreeNightlyPrior (alpha=12, low-overfit tree prior)",
        alpha=12.0, include_foreign_born=True,
    )

    prog_blocks = [
        ("v21_b1_base", ("base_clean",), "Base cleaned cols + LODGING_REGIME + BOOKING_CHANNEL + LOG_DIST_KM_DOM"),
        ("v21_b2_domain", ("base_clean", "clean_domain"), "+ clean_domain (OECD income, TRULY_SOLO, NaN-preserved ordinals)"),
        ("v21_b3_geo", ("base_clean", "clean_domain", "clean_geo"), "+ clean_geo (IS_ABROAD, DEST_COASTAL, SAME_CCAA, NON_PENINSULAR_CROSSING)"),
        ("v21_b4_foreign_born", ("base_clean", "clean_domain", "clean_geo", "foreign_born"), "+ foreign_born"),
        ("v21_b5_priors", ("base_clean", "clean_domain", "clean_geo", "foreign_born", "priors"), "+ CompactTreeNightlyPrior OOF cols"),
        ("v21_b6_hte", ALL_BLOCKS, "+ fixed domestic-only HTE_V2 (min_child_samples=20)"),
    ]
    results = {}
    for run_id, blocks, notes in prog_blocks:
        has_priors = "priors" in blocks
        cfg = ModelConfig(
            "lgb_es",
            blocks=blocks,
            apply_clean=True,
            duration_mode="sqrt",
            prior_slope_mode="sqrt",
            n_inner_folds=2,
            params={
                "mode": "tweedie",
                "tweedie_variance_power": 1.25,
                "alpha": 0.20 if has_priors else 0.0,
                "reg_lambda": 35.0,
                "min_child_samples": 20,
                "colsample_bytree": 0.45,
                "n_seeds": 3,
            },
        )
        results[run_id] = run_cv_experiment(run_id, "stage2_v21_ablations", "LightGBM-ES", cfg, repeats=(0,), notes=notes)
    return results


def v21_model_registry(include_foreign_born: bool = True) -> dict[str, tuple[str, ModelConfig, str]]:
    """zero-snooping, zero-topK course-aligned model registry for v21..v25."""
    blocks_full = LEGACY_BLOCKS if include_foreign_born else tuple(b for b in LEGACY_BLOCKS if b != "foreign_born")
    blocks_no_hte = tuple(b for b in blocks_full if b != "hte")
    blocks_pure_tree = tuple(b for b in blocks_full if b not in ("hte", "priors"))
    blocks_v25_prior = (*blocks_full, "prior_v25")

    common = dict(apply_clean=True, dup_weight_mode="none", outlier_weight_mode="none", duration_mode="sqrt", prior_slope_mode="sqrt")

    return {
        "v21_linear_structural": (
            "Linear/GLM",
            ModelConfig("linear_structural", blocks=blocks_full, **common),
            "Nested-NNLS 3-prior GLM blend (PayerPoisson + CleanNightly sqrt/concave)",
        ),
        "v21_lgb_tw125": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, **common, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.25, "alpha": 0.20, "reg_lambda": 35.0, "min_child_samples": 20, "colsample_bytree": 0.45}),
            "Clean LGBM Tweedie p=1.25 + Hessian a=0.20 + CompactTreeNightly",
        ),
        "v21_lgb_extratrees": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, **common, n_inner_folds=2, params={"mode": "extratrees", "tweedie_variance_power": 1.40, "alpha": 0.20, "reg_lambda": 25.0, "min_child_samples": 15, "colsample_bytree": 0.50}),
            "Clean LGBM extra_trees=True Tweedie p=1.40 + Hessian a=0.20",
        ),
        "v21_lgb_pow25": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, **{**common, "duration_mode": "pow25"}, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.50, "alpha": 0.20, "reg_lambda": 30.0, "min_child_samples": 20, "colsample_bytree": 0.45}),
            "Clean LGBM pow25 (n+3)^0.25 Tweedie p=1.50 + Hessian a=0.20",
        ),
        "v21_lgb_payer_ratio": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_no_hte, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "payer_ratio", "tweedie_variance_power": 1.50, "n_estimators": 2000, "min_iter": 450, "learning_rate": 0.022, "max_depth": -1, "num_leaves": 15, "min_child_samples": 15, "reg_lambda": 15.0, "reg_alpha": 0.5, "colsample_bytree": 0.55}),
            "Clean Zero-HTE LGBM ratio over PayerPoissonPrior (with clean_domain & foreign_born, unit-mean c^(2-p) weights)",
        ),
        "v21_lgb_resid_rmse": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "resid_rmse", "reg_lambda": 25.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250}),
            "Pure Euro MSE residual LGBM over CleanNightly+Payer blend (zero OOF cols)",
        ),
        "v21_cat_d4_hte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean HTE_V2 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30",
        ),
        "v21_cat_d4_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_no_hte, drop_prior_cols=True, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean Zero-HTE no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30",
        ),
        "v21_cat_d3_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_no_hte, drop_prior_cols=True, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "Clean Zero-HTE no-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30",
        ),
        "v21_cat_d4_hessian": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_no_hte, drop_prior_cols=False, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 0.90, "iterations": 3400, "n_seeds": 3}),
            "Clean Zero-HTE CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (Ordered TS)",
        ),
        "v21_cat_lossguide": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_no_hte, drop_prior_cols=False, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "grow_policy": "Lossguide", "max_leaves": 12, "l2_leaf_reg": 8.0, "learning_rate": 0.022, "rsm": 0.60, "iterations": 1700, "n_seeds": 3}),
            "Clean Zero-HTE CatBoost Lossguide max_leaves=12 Tweedie p=1.6 Hessian a=0.30",
        ),
        "v21_xgb_pure_tw17_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_pure_tree, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.7, "alpha": 0.0, "min_child_weight": 5.0, "reg_lambda": 12.0, "reg_alpha": 0.5, "subsample": 0.70, "colsample_bytree": 0.55, "colsample_bynode": 1.0, "learning_rate": 0.015, "min_iter": 550}),
            "100% Pure Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (regularized)",
        ),
        "v21_xgb_d4_nodecol_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_full, **common, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.5, "alpha": 0.20, "min_child_weight": 2.5, "reg_lambda": 18.0, "colsample_bytree": 0.50, "colsample_bynode": 0.45}),
            "Clean GPU XGBoost d4 node-subsampled Tweedie p=1.5 Hessian a=0.20",
        ),
        "v21_et_resid_bag": (
            "ExtraTrees",
            ModelConfig("et_resid", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=0, params={"min_frequency": 5}),
            "Non-boosting ExtraTrees residual over CleanNightly+Payer blend (min_freq=5)",
        ),
        "v21_kernel_nystroem": (
            "Kernel-Ridge",
            ModelConfig("kernel_nystroem", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=0, params={"min_frequency": 5}),
            "Smooth RBF Nystroem + Spline Ridge residual over CleanNightly+Payer blend",
        ),
        "v22_cat_d4_hessian": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, drop_prior_cols=False, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean v22 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (HTE_V2 + peer_context + CleanNightly concave a=25)",
        ),
        "v22_cat_d4_hte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean v22 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (HTE_V2 + peer_context)",
        ),
        "v22_lgb_pow25": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, **{**common, "duration_mode": "pow25"}, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.50, "alpha": 0.20, "reg_lambda": 30.0, "min_child_samples": 20, "colsample_bytree": 0.45}),
            "Clean v22 LGBM pow25 Tweedie p=1.50 + Hessian a=0.20 (peer_context + CleanNightly concave a=25)",
        ),
        "v22_lgb_payer_ratio": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_no_hte, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "payer_ratio", "tweedie_variance_power": 1.50, "n_estimators": 2000, "min_iter": 450, "learning_rate": 0.022, "max_depth": -1, "num_leaves": 15, "min_child_samples": 15, "reg_lambda": 15.0, "reg_alpha": 0.5, "colsample_bytree": 0.55}),
            "Clean v22 Zero-HTE LGBM ratio over PayerPoissonPrior (peer_context + clean_domain + unit-mean c^(2-p))",
        ),
        "v22_lgb_resid_rmse": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "resid_rmse", "reg_lambda": 25.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250}),
            "Clean v22 Pure Euro MSE residual LGBM over CleanNightly(+FIDELIDAD)+Payer blend (peer_context, zero OOF cols)",
        ),
        "v23_lgb_payer_ratio": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_no_hte, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "payer_ratio", "tweedie_variance_power": 1.60, "add_nightly_to_payer": True, "add_nightly_log": True, "n_estimators": 2000, "min_iter": 500, "learning_rate": 0.022, "max_depth": -1, "num_leaves": 15, "min_child_samples": 15, "reg_lambda": 15.0, "reg_alpha": 0.5, "colsample_bytree": 0.55}),
            "Clean v23 Zero-HTE LGBM ratio over PayerPoissonPrior(+abroad_lux) + NIGHTLY_TO_PAYER + OOF_NIGHTLY_LOG",
        ),
        "v23_lgb_resid_rmse": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=2, params={"mode": "resid_rmse", "reg_lambda": 25.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250}),
            "Clean v23 Pure Euro MSE residual LGBM over CleanNightly+Payer(+abroad_lux) blend (zero OOF cols)",
        ),
        "v23_lgb_pow25": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, **{**common, "duration_mode": "pow25"}, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.50, "alpha": 0.20, "reg_lambda": 30.0, "min_child_samples": 20, "colsample_bytree": 0.45}),
            "Clean v23 LGBM pow25 Tweedie p=1.50 + Hessian a=0.20 (+abroad_lux, smooth OOF prior)",
        ),
        "v23_cat_d4_hessian": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, drop_prior_cols=False, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean v23 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (+abroad_lux + PAISNACIO + FOREIGN_BORN_OUT_EU, smooth OOF prior)",
        ),
        "v23_cat_d4_hte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, drop_prior_cols=True, **common, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "Clean v23 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (+abroad_lux + PAISNACIO + FOREIGN_BORN_OUT_EU)",
        ),
        "v24_lgb_payer_pure_w10": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_no_hte, apply_clean=False, dup_weight_mode="none", outlier_weight_mode="none", duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "payer_ratio", "tweedie_variance_power": 1.50, "weight_scale": 10.0, "add_nightly_to_payer": False, "n_estimators": 1050, "learning_rate": 0.022, "max_depth": -1, "num_leaves": 15, "min_child_samples": 10, "reg_lambda": 10.0, "reg_alpha": 0.5, "colsample_bytree": 0.55, "n_seeds": 5}),
            "Clean v24 Pure Zero-HTE Zero-Nightly PayerPoisson ratio LGBM (w*10, apply_clean=False, high diversity & tail balance)",
        ),
        "v24_lgb_sqrt_tw125_sharp": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, apply_clean=False, dup_weight_mode="none", outlier_weight_mode="none", duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"mode": "tweedie", "tweedie_variance_power": 1.25, "alpha": 0.20, "n_estimators": 1600, "learning_rate": 0.018, "max_depth": 4, "num_leaves": 12, "min_child_samples": 15, "reg_lambda": 8.0, "reg_alpha": 0.5, "colsample_bytree": 0.55, "n_seeds": 5}),
            "Clean v24 Sharp sqrt(N+5) LGBM Tweedie p=1.25 Hessian a=0.20 (apply_clean=False, Spain & tail upgrade)",
        ),
        "v24_xgb_pure_lowmc_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_pure_tree, apply_clean=False, dup_weight_mode="none", outlier_weight_mode="none", duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tweedie_variance_power": 1.70, "alpha": 0.0, "normalize_weights": False, "n_estimators": 1650, "learning_rate": 0.015, "max_depth": 4, "min_child_weight": 5.0, "gamma": 0.0, "reg_lambda": 12.0, "reg_alpha": 0.5, "subsample": 0.70, "colsample_bytree": 0.55, "colsample_bynode": 1.0, "n_seeds": 3}),
            "Clean v24 100% Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (raw s^2 weights, mcw=5, apply_clean=False)",
        ),
        # --- Wave B (v25): Decoupled prior_v25, fixed encodings, Variance-Stabilized WLS & Orthogonal Zoo ---
        "v25_lgb_resid_gam05": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 0.50, "reg_lambda": 30.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250, "n_seeds": 5}),
            "v25 WLS Residual LGBM (gamma=0.50) over CleanNightly(v25)+Payer prior",
        ),
        "v25_lgb_resid_gam085": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 0.85, "reg_lambda": 30.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250, "n_seeds": 5}),
            "v25 WLS Residual LGBM (gamma=0.85, sharp Spain+Abroad balance) over CleanNightly(v25)+Payer prior",
        ),
        "v25_lgb_nightly_gam06_disag": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "nightly_resid_wls", "gamma_wls": 0.60, "disagrees_fallback": True, "reg_lambda": 30.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250, "n_seeds": 5}),
            "v25 CleanNightly-only WLS Residual LGBM (gamma=0.60 + disagrees fallback)",
        ),
        "v25_lgb_linear_tree_resid": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "linear_resid", "gamma_wls": 0.50, "linear_lambda": 60.0, "max_depth": 3, "num_leaves": 7, "min_child_samples": 45, "colsample_bytree": 0.55, "learning_rate": 0.015, "n_estimators": 2000, "min_iter": 180, "n_seeds": 5}),
            "v25 M5 Piecewise-Linear Leaf LGBM Residual (gamma=0.50, linear_lambda=60)",
        ),
        "v25_multikernel_spline": (
            "Kernel-Ridge",
            ModelConfig("multikernel_spline", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "resid_wls", "gamma_wls": 0.50, "alpha": 160.0}),
            "v25 Multi-Scale RBF+Laplacian Nystroem + Cubic Spline Ridge WLS residual (gamma=0.50)",
        ),
        "v25_multikernel_nightly": (
            "Kernel-Ridge",
            ModelConfig("multikernel_spline", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "nightly_resid_wls", "gamma_wls": 0.60, "disagrees_fallback": True, "alpha": 160.0}),
            "v25 Smooth CleanNightly-only Multi-Kernel+Spline residual (disagrees fallback)",
        ),
        "v25_svr_resid": (
            "RBF-SVR",
            ModelConfig("svr_resid", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "resid_rmse", "C": 120.0, "epsilon": 8.0}),
            "v25 Smooth RBF Support Vector Regression residual over CleanNightly(v25)+Payer prior",
        ),
        "v25_knn_prior_resid": (
            "KNN-Residual",
            ModelConfig("knn_prior_resid", blocks=blocks_v25_prior, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"k": 45, "shrink": 0.50}),
            "v25 Textbook K=45 distance-weighted KNN residual over CleanNightly(v25)+Payer prior",
        ),
        "v25_et_pow25": (
            "ExtraTrees",
            ModelConfig("et_pow25", blocks=blocks_full, apply_clean=False, native_na_applicable=True, duration_mode="pow25", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"n_estimators": 600}),
            "v25 Non-boosting ExtraTrees on safe concave pow25=(N+3)^0.25",
        ),
        "v25_rf_pow25": (
            "RandomForest",
            ModelConfig("rf_pow25", blocks=blocks_full, apply_clean=False, native_na_applicable=True, duration_mode="pow25", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"n_estimators": 600}),
            "v25 Non-boosting RandomForest on safe concave pow25=(N+3)^0.25",
        ),
        "v25_xgb_resid_gam05_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 0.50, "reg_lambda": 18.0, "min_child_weight": 5.0, "colsample_bytree": 0.50, "colsample_bynode": 0.50, "min_iter": 250, "n_seeds": 5}),
            "v25 GPU XGBoost d4 WLS Residual (gamma=0.50) over CleanNightly(v25)+Payer prior",
        ),
        "v25_xgb_pow25_tw15_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_full, apply_clean=False, native_na_applicable=True, duration_mode="pow25", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.50, "alpha": 0.20, "reg_lambda": 14.0, "min_child_weight": 5.0, "colsample_bytree": 0.50, "colsample_bynode": 0.50, "min_iter": 400, "n_seeds": 5}),
            "v25 GPU XGBoost d4 on safe concave pow25 Tweedie p=1.50 Hessian a=0.20",
        ),
        "v25_xgb_pure_tw17_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_pure_tree, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tweedie_variance_power": 1.70, "alpha": 0.0, "normalize_weights": False, "n_estimators": 1650, "learning_rate": 0.015, "max_depth": 4, "min_child_weight": 5.0, "gamma": 0.0, "reg_lambda": 12.0, "reg_alpha": 0.5, "subsample": 0.70, "colsample_bytree": 0.55, "colsample_bynode": 1.0, "n_seeds": 5}),
            "v25 Pure Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (text_norm + nativeNa, 5 seeds)",
        ),
        "v25_lgb_sqrt_tw125": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"mode": "tweedie", "tweedie_variance_power": 1.25, "alpha": 0.20, "n_estimators": 1600, "learning_rate": 0.018, "max_depth": 4, "num_leaves": 12, "min_child_samples": 15, "reg_lambda": 8.0, "reg_alpha": 0.5, "colsample_bytree": 0.55, "min_data_per_group": 100, "max_cat_to_onehot": 4, "n_seeds": 5}),
            "v25 Sharp sqrt(N+5) LGBM Tweedie p=1.25 a=0.20 (text_norm + nativeNa + fixed lodging)",
        ),
        "v25_lgb_pow25": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_full, apply_clean=False, native_na_applicable=True, duration_mode="pow25", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=2, params={"mode": "tweedie", "tweedie_variance_power": 1.50, "alpha": 0.20, "reg_lambda": 30.0, "min_child_samples": 20, "colsample_bytree": 0.45, "min_data_per_group": 100, "max_cat_to_onehot": 4, "n_seeds": 5}),
            "v25 Safe pow25 LGBM Tweedie p=1.50 a=0.20 (text_norm + nativeNa + fixed lodging)",
        ),
        "v25_lgb_payer_pure_w10": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_no_hte, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "payer_ratio", "tweedie_variance_power": 1.50, "weight_scale": 10.0, "add_nightly_to_payer": False, "n_estimators": 1050, "learning_rate": 0.022, "max_depth": -1, "num_leaves": 15, "min_child_samples": 10, "reg_lambda": 10.0, "reg_alpha": 0.5, "colsample_bytree": 0.55, "min_data_per_group": 100, "max_cat_to_onehot": 4, "n_seeds": 5}),
            "v25 Pure Zero-HTE Zero-Nightly PayerPoisson ratio LGBM (w*10, text_norm + nativeNa)",
        ),
        "v25_cat_resid_gam05": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_v25_prior, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 0.50, "depth": 4, "l2_leaf_reg": 8.0, "learning_rate": 0.025, "iterations": 2600, "min_iter": 600, "n_seeds": 3}),
            "v25 CatBoost d4 WLS Residual (gamma=0.50) over CleanNightly(v25)+Payer prior",
        ),
        "v25_cat_d4_hessian": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "v25 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (fixed STARS_ORD/lodging/NIGHTS_PER_SHARER)",
        ),
        "v25_cat_d4_hte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 4, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 3400, "n_seeds": 3}),
            "v25 No-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (fixed encodings, Spain king)",
        ),
        "v25_cat_d3_hessian": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "v25 CatBoost d3 Tweedie p=1.6 Hessian a=0.30 (fixed encodings)",
        ),
        # --- Wave D (v26): Screened Depth-3 CatBoost / Zero-Prior / Gamma-WLS Winners ---
        "v26_lgb_resid_gam110": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 1.10, "reg_lambda": 30.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250, "n_seeds": 5}),
            "v26 WLS Residual LGBM (gamma=1.10) over CleanNightly(v25)+Payer prior",
        ),
        "v26_lgb_nightly_gam090_disag": (
            "LightGBM-ES",
            ModelConfig("lgb_es", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "nightly_resid_wls", "gamma_wls": 0.90, "disagrees_fallback": True, "reg_lambda": 30.0, "min_child_samples": 18, "colsample_bytree": 0.48, "min_iter": 250, "n_seeds": 5}),
            "v26 CleanNightly-only WLS Residual LGBM (gamma=0.90 + disagrees fallback)",
        ),
        "v26_xgb_d5_resid_gam085_gpu": (
            "XGBoost-ES-GPU",
            ModelConfig("xgb_es_gpu", blocks=blocks_v25_prior, apply_clean=False, native_na_applicable=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=2, params={"mode": "resid_wls", "gamma_wls": 0.85, "max_depth": 5, "reg_lambda": 25.0, "min_child_weight": 8.0, "colsample_bytree": 0.45, "colsample_bynode": 0.45, "min_iter": 250, "n_seeds": 5}),
            "v26 GPU XGBoost d5 WLS Residual (gamma=0.85) over CleanNightly(v25)+Payer prior",
        ),
        "v26_cat_d3_hte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "v26 No-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30",
        ),
        "v26_cat_d3_tw135": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=False, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.35, "alpha": 0.25, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "v26 CatBoost d3 Tweedie p=1.35 Hessian a=0.25 (lowest long71 CatBoost)",
        ),
        "v26_cat_d3_hte_noprior_tw135": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_full, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.35, "alpha": 0.25, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "v26 No-prior-col CatBoost d3 Tweedie p=1.35 Hessian a=0.25",
        ),
        "v26_cat_d3_zte_noprior": (
            "CatBoost-ES",
            ModelConfig("cat_es", blocks=blocks_no_hte, apply_clean=True, duration_mode="sqrt", prior_slope_mode="sqrt", drop_prior_cols=True, n_inner_folds=0, params={"mode": "tweedie", "tw_p": 1.6, "alpha": 0.30, "depth": 3, "l2_leaf_reg": 5.0, "learning_rate": 0.025, "rsm": 1.0, "iterations": 4500, "n_seeds": 3}),
            "v26 Zero-HTE No-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30",
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Run clean v21/v22 Stage 2-4 experiments.")
    parser.add_argument("--stage", type=int, choices=[2, 3, 4], required=True)
    parser.add_argument("--models", nargs="*", default=None, help="Specific model keys for stage 3/4")
    parser.add_argument("--no-foreign-born", action="store_true")
    parser.add_argument("--repeats", nargs="+", type=int, default=None, help="Repeats to run (e.g. 0 or 0 1 2 100)")
    args = parser.parse_args()

    if args.stage == 2:
        run_v21_stage2_ablations()
    else:
        reg = v21_model_registry(include_foreign_born=not args.no_foreign_born)
        keys = args.models if args.models else list(reg.keys())
        if args.stage == 3:
            reps = tuple(args.repeats) if args.repeats else (0,)
            for k in keys:
                fam, cfg, notes = reg[k]
                if k.startswith("v26_"):
                    stage_name = "stage3_v26_models"
                elif k.startswith("v25_"):
                    stage_name = "stage3_v25_models"
                elif k.startswith("v24_"):
                    stage_name = "stage3_v24_models"
                elif k.startswith("v23_"):
                    stage_name = "stage3_v23_models"
                elif k.startswith("v22_"):
                    stage_name = "stage3_v22_models"
                else:
                    stage_name = "stage3_v21_models"
                run_cv_experiment(k, stage_name, fam, cfg, repeats=reps, notes=notes)
        else:
            reps = tuple(args.repeats) if args.repeats else ALL_REPEATS
            for k in keys:
                fam, cfg, notes = reg[k]
                if k.startswith("v26_"):
                    run_id = k.replace("v26_", "v26_s4_")
                    stage_name = "stage4_v26_20f"
                    tag = "20f v26"
                elif k.startswith("v25_"):
                    run_id = k.replace("v25_", "v25_s4_")
                    stage_name = "stage4_v25_20f"
                    tag = "20f v25"
                elif k.startswith("v24_"):
                    run_id = k.replace("v24_", "v24_s4_")
                    stage_name = "stage4_v24_20f"
                    tag = "20f v24"
                elif k.startswith("v23_"):
                    run_id = k.replace("v23_", "v23_s4_")
                    stage_name = "stage4_v23_20f"
                    tag = "20f v23"
                elif k.startswith("v22_"):
                    run_id = k.replace("v22_", "v22_s4_")
                    stage_name = "stage4_v22_20f"
                    tag = "20f v22"
                else:
                    run_id = k.replace("v21_", "v21_s4_")
                    stage_name = "stage4_v21_20f"
                    tag = "20f v21"
                run_cv_experiment(run_id, stage_name, fam, cfg, repeats=reps, notes=f"{tag}: {notes}")


if __name__ == "__main__":
    main()
