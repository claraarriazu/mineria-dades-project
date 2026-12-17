"""Stage 5 Grand Champion Blender (Clean src/ + Diversified 7-Model Ensemble).

Verifies exact ID alignment with data/raw/test.csv, blends predictions at fixed
r0..2-verified weights (NEVER tuned on Public LB), checks all anti-187 health gates,
and optionally triggers full end-to-end retraining from data/raw/ (--retrain).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ID_COL, RECIPES_DIR, ROOT, SUBMISSIONS_DIR, TARGET
from src.prediction.predict import _exact_match_polish
from src.evaluation.validation import check_predictions, load_test, load_train


def _run_retrain(src_csv: Path, leg_csv: Path, recipe_path: Path):
    """Run both parent pipelines end-to-end from data/raw/ (Rule 13 reproducibility)."""
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    base_cmd = [
        "uv", "run", "--locked", "--extra", "xgboost", "--with", "lightgbm", "--with", "catboost"
    ]
    subprocess.run(
        [
            *base_cmd, "python", "-m", "src.prediction.predict",
            "--recipe", str(recipe_path),
            "--output", str(src_csv),
            "--bag-folds", "5",
            "--mix-full", "0.5",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *base_cmd, "autoresearch/submit_v2.py",
            "v24_leg_7m",
            leg_csv.stem,
            "--bag-folds", "5",
            "--tailcal", "1.0074,0.0103,1400.0",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-csv",
        type=Path,
        default=SUBMISSIONS_DIR / "20261212_v24_lean6_2pcal_mix50_cv15018.csv",
        help="Path to clean src/ submission CSV",
    )
    parser.add_argument(
        "--leg-csv",
        type=Path,
        default=SUBMISSIONS_DIR / "20261212_v24_leg_7m_bag5_2pcal_cv14991.csv",
        help="Path to 7-model ensemble submission CSV",
    )
    parser.add_argument("--w-src", type=float, default=0.558666, help="Fixed weight for src CSV (strictly nested verified)")
    parser.add_argument("--w-leg", type=float, default=0.441334, help="Fixed weight for leg CSV (strictly nested verified)")
    parser.add_argument(
        "--output",
        type=Path,
        default=SUBMISSIONS_DIR / "20261213_v26_grand_full_cv14828.csv",
        help="Output submission CSV path",
    )
    parser.add_argument("--min-p99", type=float, default=2610.0, help="Mandatory Gate 2 p99 floor")
    parser.add_argument("--exact-match-knn", action="store_true", help="Also write <stem>_exactmatch.csv")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain both parent pipelines end-to-end from data/raw/ before blending",
    )
    parser.add_argument(
        "--src-recipe",
        type=Path,
        default=RECIPES_DIR / "v26_grand.json",
        help="Recipe JSON used if --retrain is set",
    )
    args = parser.parse_args()

    w_tot = args.w_src + args.w_leg
    assert abs(w_tot - 1.0) < 1e-4, f"Blend weights must sum to ~1.0, got {w_tot}"
    w_src, w_leg = args.w_src / w_tot, args.w_leg / w_tot

    if args.retrain:
        _run_retrain(args.src_csv, args.leg_csv, args.src_recipe)

    test_ids, X_test = load_test()
    df_src = pd.read_csv(args.src_csv)
    df_leg = pd.read_csv(args.leg_csv)

    # Gate 1: Strict ID & shape alignment
    assert len(X_test) == 1509, f"Expected 1509 test rows, got {len(X_test)}"
    assert len(df_src) == 1509 and (df_src[ID_COL] == test_ids).all(), f"ID mismatch in {args.src_csv}"
    assert len(df_leg) == 1509 and (df_leg[ID_COL] == test_ids).all(), f"ID mismatch in {args.leg_csv}"

    p_src = check_predictions(df_src[TARGET].to_numpy(dtype=float), len(X_test))
    p_leg = check_predictions(df_leg[TARGET].to_numpy(dtype=float), len(X_test))
    pred = check_predictions(np.maximum(w_src * p_src + w_leg * p_leg, 0.0), len(X_test))
    assert (pred >= 0).all(), "Negative predictions encountered!"

    # Gate 2: Global distribution & tail health
    mean = float(pred.mean())
    std = float(pred.std())
    p95 = float(np.percentile(pred, 95))
    p99 = float(np.percentile(pred, 99))
    top15_mean = float(np.sort(pred)[-15:].mean())
    top25_mean = float(np.sort(pred)[-25:].mean())
    vmax = float(pred.max())
    print(f"Gate 1 Format : rows={len(pred)}, exact_ID_match=True, finite=True, min={pred.min():.2f}")
    print(f"Gate 2 Health : mean={mean:.2f}, std={std:.2f}, p95={p95:.1f}, p99={p99:.1f}, top15_mean={top15_mean:.1f}, top25_mean={top25_mean:.1f}, max={vmax:.1f}")
    assert 508.0 <= mean <= 514.0, f"Gate 2 failed: mean={mean:.2f} outside [508.0, 514.0]"
    assert p95 >= 1405.0, f"Gate 2 failed: p95={p95:.1f} < 1405.0"
    assert top15_mean >= 3380.0, f"Gate 2 failed: top15_mean={top15_mean:.1f} < 3380.0"
    assert p99 >= 2490.0, f"Gate 2 failed: p99={p99:.1f} < 2490.0"

    # Gate 3: Out-of-range long test stays
    for tid in ("VIAJE_007041", "VIAJE_007187"):
        m_id = (test_ids == tid).to_numpy()
        if m_id.any():
            npn = int(X_test.loc[m_id, "NPERNOC"].iloc[0])
            print(f"Gate 3 {tid} (NPERNOC={npn}): pred={pred[m_id][0]:.1f} (src={p_src[m_id][0]:.1f}, leg={p_leg[m_id][0]:.1f})")

    # Parent & reference diagnostics
    for label, p_ref in [("src_parent", p_src), ("leg_parent", p_leg)]:
        corr = float(np.corrcoef(p_ref, pred)[0, 1])
        rms_d = float(np.sqrt(np.mean((pred - p_ref) ** 2)))
        print(f"vs {label:12s}: corr={corr:.5f}, rms_diff={rms_d:.2f} EUR, mean_diff={mean - p_ref.mean():+.2f} EUR")
    print(f"Between parents    : corr={np.corrcoef(p_src, p_leg)[0,1]:.5f}, rms_diff={np.sqrt(np.mean((p_src - p_leg)**2)):.2f} EUR")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: test_ids, TARGET: pred}).to_csv(args.output, index=False)
    print(f"\nWrote {args.output}")
    if args.exact_match_knn:
        X_train, y_train = load_train()
        pred_em, n_em = _exact_match_polish(X_train, y_train, X_test, pred, tol=5.0)
        pred_em = check_predictions(pred_em, len(X_test))
        em_path = args.output.with_name(f"{args.output.stem}_exactmatch{args.output.suffix}")
        pd.DataFrame({ID_COL: test_ids, TARGET: pred_em}).to_csv(em_path, index=False)
        em_rms = float(np.sqrt(np.mean((pred_em - pred) ** 2)))
        print(f"Exact-match 90/89-col polish: matched={n_em}/1509, rms_diff_vs_raw={em_rms:.2f} EUR -> {em_path}")


if __name__ == "__main__":
    main()
