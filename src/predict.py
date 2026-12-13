"""Stage 5: End-to-end reproducible submission pipeline from data/raw/."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ID_COL, MODELS_DIR, SEED, SUBMISSIONS_DIR, TARGET, ensure_dirs, seed_everything
from .models import ModelConfig, fit_predict_fold
from .tracking import save_checkpoint
from .validation import check_predictions, grouped_folds, load_test, load_train, make_groups, rmse


def _build_cfg(raw_cfg: dict, seed_mult: int = 1) -> ModelConfig:
    params = dict(raw_cfg.get("params", {}))
    mtype = raw_cfg["model_type"]
    if seed_mult > 1 and mtype in ("lgb_es", "xgb_es_gpu", "cat_es"):
        default_seeds = 3 if mtype == "cat_es" else 5
        params["n_seeds"] = int(params.get("n_seeds", default_seeds)) * seed_mult
    return ModelConfig(
        model_type=mtype,
        blocks=tuple(raw_cfg["blocks"]),
        apply_clean=bool(raw_cfg.get("apply_clean", True)),
        native_na_applicable=bool(raw_cfg.get("native_na_applicable", False)),
        duration_mode=raw_cfg.get("duration_mode", "sqrt"),
        prior_slope_mode=raw_cfg.get("prior_slope_mode", "sqrt"),
        dup_weight_mode=raw_cfg.get("dup_weight_mode", "none"),
        outlier_weight_mode=raw_cfg.get("outlier_weight_mode", "none"),
        drop_prior_cols=bool(raw_cfg.get("drop_prior_cols", False)),
        n_inner_folds=int(raw_cfg.get("n_inner_folds", 2)),
        params=params,
    )


def _exact_match_polish(
    X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, base_pred: np.ndarray, tol: float = 5.0
) -> tuple[np.ndarray, int]:
    """Optional Stage-2 exact 90-col + 89-col (no-TIPOVIAJ) train lookup when matched targets agree within `tol` EUR."""
    cols90 = [c for c in X_train.columns if c not in ("MES", "ANYO")]
    cols89 = [c for c in cols90 if c != "TIPOVIAJ"]
    polished = base_pred.copy()
    matched = np.zeros(len(X_test), dtype=bool)
    for cols in (cols90, cols89):
        k_tr = pd.util.hash_pandas_object(X_train[cols].astype("object").fillna("__NA__").astype(str), index=False).to_numpy()
        k_te = pd.util.hash_pandas_object(X_test[cols].astype("object").fillna("__NA__").astype(str), index=False).to_numpy()
        df_lk = pd.DataFrame({"k": k_tr, "y": y_train}).groupby("k")["y"].agg(["mean", "min", "max"])
        valid = df_lk[(df_lk["max"] - df_lk["min"]) <= tol]["mean"]
        hits = pd.Series(k_te).map(valid).to_numpy(dtype=float)
        take = (~matched) & np.isfinite(hits)
        polished[take] = hits[take]
        matched |= take
    return np.maximum(polished, 0.0), int(matched.sum())


def main():
    parser = argparse.ArgumentParser(description="End-to-end training and submission from data/raw/.")
    parser.add_argument("--recipe", type=Path, required=True, help="Path to frozen recipe JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path under submissions/")
    parser.add_argument("--bag-folds", type=int, default=10, help="Outer grouped CV bagging folds on full train.csv")
    parser.add_argument(
        "--mix-full",
        type=float,
        default=0.0,
        help="Weight in [0, 1] on full-train fit blended with (1 - mix_full) K-fold bag; 1.0 runs 100%% full-train only",
    )
    parser.add_argument("--seed-mult", type=int, default=1, help="Multiplier on n_seeds for tree models (e.g. 2)")
    parser.add_argument("--exact-match-knn", action="store_true", help="Also write <stem>_exactmatch.csv using exact 90/89-col train matches")
    args = parser.parse_args()
    assert 0.0 <= args.mix_full <= 1.0, f"--mix-full must be in [0, 1], got {args.mix_full}"
    assert args.seed_mult >= 1, f"--seed-mult must be >= 1, got {args.seed_mult}"

    t0 = time.time()
    ensure_dirs()
    seed_everything(SEED)
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))

    X_train, y_train = load_train()
    test_ids, X_test = load_test()
    assert len(X_train) == 6034, f"Expected 6034 train rows, got {len(X_train)}"
    assert len(X_test) == 1509, f"Expected 1509 test rows, got {len(X_test)}"

    full_only = args.mix_full >= 1.0 - 1e-12
    groups = make_groups(X_train)
    bag_folds = max(2, args.bag_folds)
    members = recipe["members"]

    oof_blend = np.zeros(len(y_train), dtype=float)
    test_blend = np.zeros(len(X_test), dtype=float)
    test_bag_blend = np.zeros(len(X_test), dtype=float)
    test_full_blend = np.zeros(len(X_test), dtype=float)

    for idx_m, m_spec in enumerate(members):
        rid = m_spec["run_id"]
        w = float(m_spec["weight"])
        cfg = _build_cfg(m_spec["config"], seed_mult=args.seed_mult)
        tm = time.time()

        if full_only:
            test_m, _, _, full_saved = fit_predict_fold(
                X_train, y_train, X_test, cfg, seed=SEED + 90000 + 500 * idx_m, return_models=True
            )
            test_full_blend += w * test_m
            test_blend += w * test_m
            if full_saved is not None:
                save_checkpoint(f"{recipe['recipe_name']}_full__{rid}", full_saved)
            print(
                f"  [full] {rid:28s} (w={w:.4f}) | test_mean={test_m.mean():.2f}, "
                f"p99={np.percentile(test_m, 99):.1f}, max={test_m.max():.1f} ({time.time()-tm:.1f}s)",
                flush=True,
            )
            continue

        oof_m = np.empty(len(y_train), dtype=float)
        test_preds_m = []
        fold_models = []
        for f, (tr, va) in enumerate(grouped_folds(groups, repeat=777, n_folds=bag_folds)):
            X_both = pd.concat([X_train.iloc[va], X_test], ignore_index=True)
            seed = SEED + 50000 + 500 * idx_m + 10 * f
            p_both, _, _, saved = fit_predict_fold(
                X_train.iloc[tr], y_train[tr], X_both, cfg, seed=seed, return_models=True
            )
            oof_m[va] = p_both[: len(va)]
            test_preds_m.append(p_both[len(va) :])
            if saved is not None:
                fold_models.append(saved)

        test_bag_m = np.mean(test_preds_m, axis=0)
        if args.mix_full > 0.0:
            test_full_m, _, _, full_saved = fit_predict_fold(
                X_train, y_train, X_test, cfg, seed=SEED + 90000 + 500 * idx_m, return_models=True
            )
            test_m = args.mix_full * test_full_m + (1.0 - args.mix_full) * test_bag_m
            test_full_blend += w * test_full_m
        else:
            test_m = test_bag_m

        oof_blend += w * oof_m
        test_bag_blend += w * test_bag_m
        test_blend += w * test_m
        if fold_models:
            save_checkpoint(f"{recipe['recipe_name']}__{rid}", fold_models)

        extra = ""
        if args.mix_full > 0.0:
            fvb = float(np.sqrt(np.mean((test_full_m - test_bag_m) ** 2)))
            extra = f", full_vs_bag_rms={fvb:.2f}"
        print(
            f"  [bag{bag_folds}] {rid:28s} (w={w:.4f}) | full_train_oof_rmse={rmse(y_train, oof_m):.2f} | "
            f"test_mean={test_m.mean():.2f}, max={test_m.max():.1f}{extra} ({time.time()-tm:.1f}s)",
            flush=True,
        )

    if (not full_only) and args.mix_full > 0.0:
        ens_fvb = float(np.sqrt(np.mean((test_full_blend - test_bag_blend) ** 2)))
        print(f"Ensemble full vs {bag_folds}-fold bag RMS diff: {ens_fvb:.2f} EUR (mix_full={args.mix_full:.2f})", flush=True)

    tc = recipe.get("tailcal", {"a": 1.0, "b": 0.0, "threshold": 1400.0})
    a, b, thr = float(tc["a"]), float(tc["b"]), float(tc["threshold"])
    oof_final = np.maximum(a * oof_blend + b * np.maximum(oof_blend - thr, 0.0), 0.0)
    pred_final = np.maximum(a * test_blend + b * np.maximum(test_blend - thr, 0.0), 0.0)
    pred_final = check_predictions(pred_final, len(X_test))
    assert (pred_final >= 0).all(), "Negative predictions found!"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: test_ids, TARGET: pred_final}).to_csv(args.output, index=False)

    if not full_only:
        print(f"\nFull-train {bag_folds}-fold OOF ensemble RMSE: {rmse(y_train, oof_final):.2f} EUR", flush=True)
    print(f"Wrote {args.output} ({time.time()-t0:.1f}s)", flush=True)
    print(
        f"Stats: mean={pred_final.mean():.2f}, std={pred_final.std():.2f}, "
        f"p95={np.percentile(pred_final, 95):.1f}, p99={np.percentile(pred_final, 99):.1f}, max={pred_final.max():.1f}",
        flush=True,
    )
    if args.exact_match_knn:
        pred_em, n_em = _exact_match_polish(X_train, y_train, X_test, pred_final, tol=5.0)
        pred_em = check_predictions(pred_em, len(X_test))
        em_path = args.output.with_name(f"{args.output.stem}_exactmatch{args.output.suffix}")
        pd.DataFrame({ID_COL: test_ids, TARGET: pred_em}).to_csv(em_path, index=False)
        em_rms = float(np.sqrt(np.mean((pred_em - pred_final) ** 2)))
        print(f"Exact-match 90/89-col polish: matched={n_em}/1509, rms_diff_vs_raw={em_rms:.2f} EUR -> {em_path}", flush=True)

    # Verify extreme test stays (NPERNOC = 110 and 174)
    for tid in ("VIAJE_007041", "VIAJE_007187"):
        m_id = (test_ids == tid).to_numpy()
        if m_id.any():
            print(f"  Extreme stay {tid} (NPERNOC={int(X_test.loc[m_id, 'NPERNOC'].iloc[0])}): {pred_final[m_id][0]:.1f} EUR")


if __name__ == "__main__":
    main()
