"""Reproducible submission generator for validated overnight_lab ensembles.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost \
      --with lightgbm --with catboost autoresearch/submit_v2.py <recipe> <output_name>

Fits every member of the named recipe on 100% of data/raw/train.csv, checks
all competition format invariants (1509 rows, exact ID order, finite, >=0),
and writes submissions/<output_name>.csv.
"""

import argparse
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cat
import overnight_lab as lab
import prepare
import wave7_clean_nonte as w7
import wave8_zero_te_superstars as w8
import wave11_multiscale_robust as w11
import wave14_final_polish as w14
import wave15_geo_rollout as w15
import wave16_context_v2 as w16
import wave17_v3_breakthrough as w17
import wave18_final_geo_v2 as w18
import wave19_rare as w19
import wave20_payer_superstar as w20
import wave21_nightly_v3_rollout as w21
import wave22_cat_d5_revolution as w22
import wave24_leaves9_and_xgb as w24
import wave25_break_150 as w25
import wave26_d4_goldmine as w26
import wave33_sqrt_and_tail_cat as w33
import wave35_nightly_prior_feature_breakthrough as w35
import wave37_logscale_forensic as w37
import wave39_break_150_and_long71 as w39
import wave40_superlearner_rf_and_tail as w40
import wave41_safe_sqrt_forensic as w41
import wave42_tail_unbiased_models as w42
import wave45_hessian_cat_goldmine as w45
import wave47_final_hessian_polish as w47

RECIPES = {
    "v7_zero_te_clean": {
        "base_payer_cost": 0.15,
        "payer_orig_lgb_dom": 0.10,
        "nightly_v2_lgb": 0.13,
        "cat_nightly_resid": 0.14,
        "base_xgb": 0.18,
        "xgb_clean_tw": 0.04,
        "cat_clean_tw": 0.11,
        "base_cat_tw": 0.10,
        "hgb_clean_gamma": 0.062,
    },
    "v10_zero_te_geo": {
        "base_payer_cost": 0.05,
        "payer_geo_lgb": 0.19,
        "nightly_v2_geo_lgb": 0.16,
        "cat_nightly_resid": 0.14,
        "xgb_geo_v3_tw17": 0.22,
        "cat_clean_tw": 0.13,
        "base_cat_tw": 0.122,
    },
    "v14_zero_te_d5": {
        "payer_geo_rare_lgb": 0.15,
        "payer_rare_v2_lgb": 0.13,
        "nightly_v3_rare_lgb": 0.11,
        "cat_nightly_v3_d5": 0.08,
        "cat_nightly_resid": 0.09,
        "xgb_geo_v3_lowmc_tw17": 0.15,
        "xgb_geo_v3_d5_tw17": 0.10,
        "cat_clean_d5_tw15": 0.20,
    },
    "v24_leg_7m": {
        "payer_sqrt_forensic_lgb": 0.2351,
        "cat_d4_sqrt_forensic_tw16_a03": 0.1697,
        "cat_d4_tailfeat_sqrt_tw16_a03": 0.1212,
        "cat_d4_v3_tailfeat_tw16": 0.1057,
        "xgb_geo_v3_lowmc_tw17": 0.1435,
        "lgb_d4_sqrt_forensic_tw125_a02": 0.1363,
        "cat_d3_v3_nightly_lux_tw17": 0.0885,
    },
    "v26_leg": {
        "payer_sqrt_forensic_lgb": 0.247924,
        "cat_d4_sqrt_forensic_tw16_a03": 0.250863,
        "cat_d4_tailfeat_sqrt_tw16_a03": 0.249302,
        "xgb_geo_v3_lowmc_tw17": 0.251912,
    },
}


def fit_predict_member_full(name, X, y, Xt, cat_seeds=3):
    """Fit a named model on full train.csv; bag single-seed CatBoosts over cat_seeds for stability."""
    if name in ("base_cat_tw", "base_cat_rmse"):
        loss = "Tweedie:variance_power=1.5" if name == "base_cat_tw" else "RMSE"
        preds = []
        for s in range(cat_seeds):
            with patch.dict(cat.CAT, loss_function=loss), patch.object(cat, "RS", prepare.SEED + 100 * s):
                preds.append(prepare._check(cat.fit_predict(X, y, Xt), len(Xt)))
        return np.mean(preds, axis=0)
    for reg in (
        lab.MODELS, w7.REGISTRY, w8.REGISTRY, w11.REGISTRY, w14.REGISTRY,
        w15.REGISTRY, w16.REGISTRY, w17.REGISTRY, w18.REGISTRY, w19.REGISTRY,
        w20.REGISTRY, w21.REGISTRY, w22.REGISTRY,
        w24.REGISTRY, w25.REGISTRY, w26.REGISTRY, w33.REGISTRY, w35.REGISTRY,
        w37.REGISTRY, w39.REGISTRY, w40.REGISTRY, w41.REGISTRY,
        w42.REGISTRY, w45.REGISTRY, w47.REGISTRY,
    ):
        if name in reg:
            return prepare._check(reg[name](X, y, Xt), len(Xt))
    raise KeyError(f"Unknown model: {name}")


def fit_predict_recipe(weights, X, y, Xt, cat_seeds=3, prefix=""):
    pred = np.zeros(len(Xt), dtype=float)
    for m, w in weights.items():
        if w <= 0:
            continue
        tm = time.time()
        pm = fit_predict_member_full(m, X, y, Xt, cat_seeds=cat_seeds)
        pred += w * pm
        print(f"  {prefix}fitted {m:22s} (w={w:.4f}) -> mean={pm.mean():.2f}, max={pm.max():.1f} ({time.time()-tm:.1f}s)", flush=True)
    return np.maximum(pred, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=sorted(RECIPES.keys()))
    parser.add_argument("name", help="Output filename stem under submissions/")
    parser.add_argument("--cat-seeds", type=int, default=3)
    parser.add_argument("--bag-folds", type=int, default=0,
                        help="If >0 (e.g. 5), also fit K grouped CV folds on all train.csv and blend 50%% full + 50%% K-fold avg.")
    parser.add_argument("--tailcal", type=str, default="",
                        help="Optional 2-param tail calibration 'a,b,thr' applied as a*p + b*max(p-thr, 0).")
    args = parser.parse_args()

    t0 = time.time()
    X, y = prepare.load_train()
    ids, Xt = prepare.load_test()
    weights = RECIPES[args.recipe]

    print("=== FULL-TRAIN FIT (6,034 rows) ===", flush=True)
    pred_full = fit_predict_recipe(weights, X, y, Xt, cat_seeds=args.cat_seeds, prefix="[full] ")

    if args.bag_folds > 0:
        print(f"\n=== {args.bag_folds}-FOLD GROUPED BAGGING ON FULL TRAIN (6,034 rows) ===", flush=True)
        groups = prepare.make_groups(X)
        rng = np.random.default_rng(prepare.SEED + 777)
        uniq = rng.permutation(np.unique(groups))
        fold_of_group = dict(zip(uniq, np.arange(len(uniq)) % args.bag_folds))
        fold = np.array([fold_of_group[g] for g in groups])
        oof_full = np.empty(len(y), dtype=float)
        fold_test_preds = []
        fold_rmses = []
        for f in range(args.bag_folds):
            tr = np.where(fold != f)[0]
            va = np.where(fold == f)[0]
            # Fit on tr, predict BOTH va and Xt in one pass by stacking X_va + Xt
            X_both = pd.concat([X.iloc[va], Xt], ignore_index=True)
            p_both = fit_predict_recipe(weights, X.iloc[tr], y[tr], X_both, cat_seeds=max(1, args.cat_seeds - 1), prefix=f"[f{f}] ")
            p_va = p_both[:len(va)]
            p_te = p_both[len(va):]
            oof_full[va] = p_va
            fold_test_preds.append(p_te)
            fr = prepare.rmse(y[va], p_va)
            fold_rmses.append(fr)
            print(f"  --> Full-train fold {f} RMSE: {fr:.2f}", flush=True)
        pred_bag = np.mean(fold_test_preds, axis=0)
        print(f"\nFull-train {args.bag_folds}-fold grouped CV: mean={np.mean(fold_rmses):.2f} +/- {np.std(fold_rmses, ddof=1):.2f}, pooled={prepare.rmse(y, oof_full):.2f}", flush=True)
        print(f"Full vs Bagged test RMS diff: {np.sqrt(np.mean((pred_full - pred_bag)**2)):.2f} EUR", flush=True)
        pred = 0.5 * pred_full + 0.5 * pred_bag
    else:
        pred = pred_full

    if args.tailcal:
        a, b, thr = [float(x) for x in args.tailcal.split(",")]
        pred = a * pred + b * np.maximum(pred - thr, 0.0)
        if args.bag_folds > 0:
            oof_cal = np.maximum(a * oof_full + b * np.maximum(oof_full - thr, 0.0), 0.0)
            cal_rmses = [prepare.rmse(y[fold == f], oof_cal[fold == f]) for f in range(args.bag_folds)]
            print(f"Calibrated full-train {args.bag_folds}-fold grouped CV ({a:.4f}, {b:.4f}, thr={thr:.1f}): "
                  f"mean={np.mean(cal_rmses):.2f} +/- {np.std(cal_rmses, ddof=1):.2f}, pooled={prepare.rmse(y, oof_cal):.2f}", flush=True)

    pred = np.maximum(pred, 0.0)
    assert len(pred) == 1509, f"expected 1509 rows, got {len(pred)}"
    assert np.isfinite(pred).all(), "non-finite predictions"
    assert (pred >= 0).all(), "negative predictions"

    out = prepare.ROOT / "submissions" / f"{args.name}.csv"
    pd.DataFrame({prepare.ID_COL: ids, prepare.TARGET: pred}).to_csv(out, index=False)
    print(f"\nWrote {out} ({time.time()-t0:.1f}s)")
    print(f"Stats: mean={pred.mean():.2f}, std={pred.std():.2f}, p95={np.percentile(pred,95):.1f}, p99={np.percentile(pred,99):.1f}, max={pred.max():.1f}")

    for tid in ("VIAJE_007041", "VIAJE_007187"):
        m_id = (ids == tid).to_numpy()
        if m_id.any():
            print(f"  Extreme stay {tid} (NPERNOC={int(Xt.loc[m_id, 'NPERNOC'].iloc[0])}): {pred[m_id][0]:.1f} EUR")

    ref_path = prepare.ROOT / "submissions" / "20261202_selective_nightly_cv15410.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)[prepare.TARGET].to_numpy()
        corr = float(np.corrcoef(ref, pred)[0, 1])
        rms_diff = float(np.sqrt(np.mean((pred - ref) ** 2)))
        print(f"vs selective_nightly (LB 180.01): corr={corr:.5f}, rms_diff={rms_diff:.2f} EUR, mean_diff={pred.mean()-ref.mean():+.2f} EUR")


if __name__ == "__main__":
    main()
