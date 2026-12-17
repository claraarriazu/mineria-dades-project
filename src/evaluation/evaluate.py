"""Evaluate ensembles with nested cross-validation and export their recipes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import EXPERIMENTS_DIR, NON_MARKET_LODGING, RECIPES_DIR, ensure_dirs
from src.evaluation.tracking import load_oof, load_runs, log_run
from src.modeling.train import v21_model_registry
from src.evaluation.validation import compute_diagnostics, get_dev_split, grouped_folds, rmse


def _fit_nnls_weights(P: np.ndarray, y: np.ndarray, reg_l2: float = 8000.0) -> np.ndarray:
    """Constrained non-negative simplex weights with MSE-scaled L2 shrinkage toward uniform."""
    m = P.shape[1]
    u = np.full(m, 1.0 / m)
    n = float(len(y))
    scale = 1e-4

    def obj(w):
        r = y - P @ w
        return (float(np.mean(r ** 2)) + reg_l2 * float(np.sum((w - u) ** 2))) * scale

    def jac(w):
        r = y - P @ w
        g = (-2.0 / n) * (P.T @ r) + 2.0 * reg_l2 * (w - u)
        return g * scale

    res = minimize(
        obj,
        x0=u,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def _fit_tail_cal(p: np.ndarray, y: np.ndarray, threshold: float = 1400.0, l2: float = 1e6) -> tuple[float, float]:
    """Fit gentle 2-param monotone tail calibration: a * p + b * max(p - threshold, 0)."""
    hinge = np.maximum(p - threshold, 0.0)
    n = float(len(y))
    scale = 1e-4

    def obj(params):
        a, b = params
        r = y - (a * p + b * hinge)
        return (float(np.mean(r ** 2)) + l2 * ((a - 1.0) ** 2 + b ** 2)) * scale

    def jac(params):
        a, b = params
        r = y - (a * p + b * hinge)
        da = (-2.0 / n) * float(np.dot(p, r)) + 2.0 * l2 * (a - 1.0)
        db = (-2.0 / n) * float(np.dot(hinge, r)) + 2.0 * l2 * b
        return np.array([da, db]) * scale

    res = minimize(
        obj,
        x0=np.array([1.0, 0.0]),
        jac=jac,
        method="SLSQP",
        bounds=[(0.985, 1.015), (0.0, 0.035)],
    )
    return float(res.x[0]), float(res.x[1])


def _apply_tail_cal(p: np.ndarray, a: float, b: float, threshold: float = 1400.0) -> np.ndarray:
    return np.maximum(a * p + b * np.maximum(p - threshold, 0.0), 0.0)


def nested_cv_ensemble(
    run_ids: list[str],
    use_tailcal: bool = True,
    reg_l2: float = 8000.0,
    threshold: float = 1400.0,
):
    """Evaluate ensemble weights + OOF-fitted tail calibration strictly inside nested CV."""
    X_dev, y_dev, g_dev = get_dev_split()
    oofs = {rid: load_oof(rid) for rid in run_ids}
    repeats = sorted(set.intersection(*(set(oofs[r].keys()) for r in run_ids)))

    nested_raw_oofs: dict[int, np.ndarray] = {}
    nested_oofs: dict[int, np.ndarray] = {}
    fold_weights = []
    fold_cals = []

    for r in repeats:
        P_r = np.column_stack([oofs[rid][r] for rid in run_ids])
        raw_r = np.empty(len(y_dev), dtype=float)
        oof_r = np.empty(len(y_dev), dtype=float)
        for tr, va in grouped_folds(g_dev, r):
            w = _fit_nnls_weights(P_r[tr], y_dev[tr], reg_l2=reg_l2)
            fold_weights.append(w)
            p_va = P_r[va] @ w
            raw_r[va] = np.maximum(p_va, 0.0)
            if use_tailcal:
                p_tr_oof = np.empty(len(tr), dtype=float)
                for jtr, jva in grouped_folds(g_dev[tr], r, n_folds=4):
                    w_in = _fit_nnls_weights(P_r[tr][jtr], y_dev[tr][jtr], reg_l2=reg_l2)
                    p_tr_oof[jva] = P_r[tr][jva] @ w_in
                a, b = _fit_tail_cal(p_tr_oof, y_dev[tr], threshold=threshold)
                fold_cals.append((a, b))
                oof_r[va] = _apply_tail_cal(p_va, a, b, threshold=threshold)
            else:
                fold_cals.append((1.0, 0.0))
                oof_r[va] = np.maximum(p_va, 0.0)
        nested_raw_oofs[r] = raw_r
        nested_oofs[r] = oof_r

    mean_w = np.mean(fold_weights, axis=0)
    mean_w = mean_w / mean_w.sum()
    mean_a, mean_b = np.mean(fold_cals, axis=0)

    P_all = np.vstack([np.column_stack([oofs[rid][r] for rid in run_ids]) for r in repeats])
    y_all = np.tile(y_dev, len(repeats))
    full_w = _fit_nnls_weights(P_all, y_all, reg_l2=reg_l2 * len(repeats))
    if use_tailcal:
        # Fit full tail calibration strictly on nested raw OOF predictions (never in-sample mean_w)
        nested_raw_all = np.concatenate([nested_raw_oofs[r] for r in repeats])
        full_a, full_b = _fit_tail_cal(nested_raw_all, y_all, threshold=threshold)
    else:
        full_a, full_b = (1.0, 0.0)

    repeat100_stability = None
    if set([0, 1, 2, 100]).issubset(repeats):
        P_012 = np.vstack([np.column_stack([oofs[rid][r] for rid in run_ids]) for r in (0, 1, 2)])
        y_012 = np.tile(y_dev, 3)
        w_012 = _fit_nnls_weights(P_012, y_012, reg_l2=reg_l2 * 3.0)
        P_100 = np.column_stack([oofs[rid][100] for rid in run_ids])
        p_100 = P_100 @ w_012
        if use_tailcal:
            r_raws = [nested_raw_oofs[r] for r in (0, 1, 2)]
            a_012, b_012 = _fit_tail_cal(np.concatenate(r_raws), y_012, threshold=threshold)
            p_100 = _apply_tail_cal(p_100, a_012, b_012, threshold=threshold)
        repeat100_stability = float(np.mean([rmse(y_dev[va], p_100[va]) for _, va in grouped_folds(g_dev, 100)]))

    metrics = compute_diagnostics(X_dev, y_dev, nested_oofs, g_dev)
    if repeat100_stability is not None:
        metrics["repeat100_stability_cv"] = round(repeat100_stability, 4)
    return {
        "metrics": metrics,
        "nested_oofs": nested_oofs,
        "mean_weights": dict(zip(run_ids, [round(float(x), 4) for x in mean_w])),
        "full_weights": dict(zip(run_ids, [round(float(x), 4) for x in full_w])),
        "mean_tailcal": {"a": round(float(mean_a), 5), "b": round(float(mean_b), 5), "threshold": threshold},
        "full_tailcal": {"a": round(float(full_a), 5), "b": round(float(full_b), 5), "threshold": threshold},
        "oofs_by_member": oofs,
        "repeats": repeats,
    }


def export_recipe(
    recipe_name: str,
    member_configs: dict[str, dict],
    weights: dict[str, float],
    tailcal: dict,
    metrics: dict,
) -> Path:
    ensure_dirs()
    kept = [(rid, float(w)) for rid, w in weights.items() if w > 1e-4]
    tot = sum(w for _, w in kept) or 1.0
    payload = {
        "recipe_name": recipe_name,
        "metrics": metrics,
        "tailcal": tailcal,
        "members": [
            {"run_id": rid, "weight": round(w / tot, 6), "config": member_configs[rid]}
            for rid, w in kept
        ],
    }
    out = RECIPES_DIR / f"{recipe_name}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def apply_recipe_postprocess(
    preds_by_id: dict[str, np.ndarray],
    recipe: dict,
    X_raw: pd.DataFrame,
) -> np.ndarray:
    """Combine member predictions via frozen recipe weights, optional regime gate, calibration, and floor."""
    members = recipe["members"]
    weights = np.array([float(m["weight"]) for m in members], dtype=float)
    rids = [m["run_id"] for m in members]
    P = np.column_stack([preds_by_id[r] for r in rids])
    p = np.maximum(P @ weights, 0.0)

    gate = recipe.get("regime_gate")
    if gate:
        d_oeu = float(gate.get("d_outeu", 0.0))
        d_esp = float(gate.get("d_es_paid", 0.0))
        if d_oeu > 0.0:
            is_svr = np.array(["_svr_" in r for r in rids], dtype=bool)
            if is_svr.any():
                w_svr = weights[is_svr] / max(float(weights[is_svr].sum()), 1e-12)
                p_svr = P[:, is_svr] @ w_svr
                m_oeu = (~X_raw["PAISDEST"].isin(["España", "Resto de Europa"])).to_numpy()
                p[m_oeu] = (1.0 - d_oeu) * p[m_oeu] + d_oeu * p_svr[m_oeu]
        if d_esp > 0.0:
            is_tree = np.array([any(t in r for t in ("_lgb_raw_", "_cat_")) for r in rids], dtype=bool)
            if is_tree.any():
                w_tr = weights[is_tree] / max(float(weights[is_tree].sum()), 1e-12)
                p_tr = P[:, is_tree] @ w_tr
                m_esp = ((X_raw["PAISDEST"] == "España") & (~X_raw["ALOJAPRIN"].isin(NON_MARKET_LODGING))).to_numpy()
                p[m_esp] = (1.0 - d_esp) * p[m_esp] + d_esp * p_tr[m_esp]

    bcal = recipe.get("bias_cal")
    if bcal and abs(float(bcal.get("c", 0.0))) > 1e-12:
        c = float(bcal["c"])
        pw = float(bcal.get("power", 0.5))
        p = p + c * (np.maximum(p, 1.0) ** pw)

    tc = recipe.get("tailcal", {"a": 1.0, "b": 0.0, "threshold": 1400.0})
    a, b, thr = float(tc["a"]), float(tc["b"]), float(tc["threshold"])
    if abs(a - 1.0) > 1e-12 or abs(b) > 1e-12:
        p = a * p + b * np.maximum(p - thr, 0.0)

    floor = float(recipe.get("pred_floor", 0.0))
    return np.maximum(p, floor)


def main():
    parser = argparse.ArgumentParser(description="Stage 5 nested-CV ensemble evaluation & diagnostics.")
    parser.add_argument("--runs", nargs="+", required=True, help="Stage 4 run IDs in artifacts/oof/")
    parser.add_argument("--recipe-name", default="v21_clean_full")
    parser.add_argument("--reg-l2", type=float, default=8000.0)
    parser.add_argument("--no-tailcal", action="store_true")
    args = parser.parse_args()

    X_dev, y_dev, g_dev = get_dev_split()
    res_raw = nested_cv_ensemble(args.runs, use_tailcal=False, reg_l2=args.reg_l2)
    res_cal = nested_cv_ensemble(args.runs, use_tailcal=True, reg_l2=args.reg_l2)
    use_cal = (
        not args.no_tailcal
        and res_cal["metrics"]["val_rmse"] < res_raw["metrics"]["val_rmse"] - 0.02
        and res_cal["metrics"]["max_fold"] <= res_raw["metrics"]["max_fold"] + 0.5
    )
    chosen = res_cal if use_cal else res_raw

    log_run(
        run_id=f"{args.recipe_name}_raw",
        stage="stage5_ensembles",
        model_family="NestedEnsemble",
        config={"members": args.runs, "tailcal": False, "reg_l2": args.reg_l2},
        metrics=res_raw["metrics"],
        runtime_s=0.0,
        notes=f"Strictly nested-CV NNLS weights (raw, reg_l2={args.reg_l2:g})",
    )
    log_run(
        run_id=f"{args.recipe_name}_tailcal",
        stage="stage5_ensembles",
        model_family="NestedEnsemble",
        config={"members": args.runs, "tailcal": True, "reg_l2": args.reg_l2, **res_cal["mean_tailcal"]},
        metrics=res_cal["metrics"],
        runtime_s=0.0,
        notes=f"Strictly nested-CV NNLS + OOF 2-param tailcal (reg_l2={args.reg_l2:g})",
    )

    resid_mat = np.column_stack([chosen["oofs_by_member"][rid][0] - y_dev for rid in args.runs])
    corr = np.corrcoef(resid_mat.T)

    diag_lines = [
        f"# Stage 5 Diagnostics: `{args.recipe_name}`",
        "",
        "## Nested-CV Summary",
        f"- **Raw nested-CV:** `{res_raw['metrics']['val_rmse']:.2f} ± {res_raw['metrics']['fold_sd']:.2f}` | r100=`{res_raw['metrics']['rep_means'].get('r100', float('nan')):.2f}` | repeat100_stab=`{res_raw['metrics'].get('repeat100_stability_cv', float('nan')):.2f}` | maxF=`{res_raw['metrics']['max_fold']:.2f}` | long71=`{res_raw['metrics']['long71_rmse']:.2f}`",
        f"- **Tail-calibrated nested-CV:** `{res_cal['metrics']['val_rmse']:.2f} ± {res_cal['metrics']['fold_sd']:.2f}` | r100=`{res_cal['metrics']['rep_means'].get('r100', float('nan')):.2f}` | repeat100_stab=`{res_cal['metrics'].get('repeat100_stability_cv', float('nan')):.2f}` | maxF=`{res_cal['metrics']['max_fold']:.2f}` | long71=`{res_cal['metrics']['long71_rmse']:.2f}`",
        f"- **Selected mode:** `{'tailcal' if use_cal else 'raw'}` | params=`{chosen['mean_tailcal']}`",
        "",
        "## Member Weights (Mean Nested CV)",
        "| Member | Weight |",
        "|---|---:|",
        *[f"| `{rid}` | {w:.4f} |" for rid, w in chosen["mean_weights"].items()],
        "",
        "## Spending-Bucket Error Breakdown",
        "| Bucket | N | RMSE | Bias | SE Share % |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {b} | {v['n']} | {v['rmse']:.2f} | {v['bias']:+.2f} | {v['se_share_pct']:.1f}% |"
            for b, v in chosen["metrics"]["buckets"].items()
        ],
        "",
        "## Residual Correlation Matrix (r=0)",
        "```",
        "        " + " ".join(f"{rid[:10]:>10s}" for rid in args.runs),
        *[
            f"{args.runs[i][:10]:>8s}" + " ".join(f"{corr[i, j]:10.3f}" for j in range(len(args.runs)))
            for i in range(len(args.runs))
        ],
        "```",
    ]
    diag_path = EXPERIMENTS_DIR / "diagnostics.md"
    diag_path.write_text("\n".join(diag_lines), encoding="utf-8")
    print(f"Wrote {diag_path}")

    logged = {r["run_id"]: r["config"] for r in load_runs()}
    reg = v21_model_registry()
    member_configs = {}
    for rid in args.runs:
        if rid in logged:
            member_configs[rid] = logged[rid]
        elif rid in reg:
            member_configs[rid] = asdict(reg[rid][1])
        else:
            raise KeyError(f"Config for {rid} not found in experiments/runs.jsonl or v21_model_registry()")

    recipe_path = export_recipe(
        args.recipe_name,
        member_configs,
        chosen["mean_weights"],
        chosen["mean_tailcal"] if use_cal else {"a": 1.0, "b": 0.0, "threshold": 1400.0},
        chosen["metrics"],
    )
    print(f"Exported recipe to {recipe_path}")


if __name__ == "__main__":
    main()
