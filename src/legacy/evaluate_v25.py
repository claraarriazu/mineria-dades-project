"""Wave C: Strictly group-nested 20f CV ensemble optimization, 89-col check & regime transfer."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import ALL_REPEATS, NON_MARKET_LODGING, OOF_DIR, RECIPES_DIR, ROOT
from src.evaluation.tracking import load_oof, log_run
from src.modeling.train import v21_model_registry
from src.evaluation.validation import compute_diagnostics, get_dev_split, grouped_folds, make_groups, paired_bootstrap_ci, rmse


def load_any_oof(spec: str) -> dict[int, np.ndarray]:
    """Load 20f OOF from artifacts/oof/<id>.npz or leg:<lab_name> from autoresearch/cache/lab/."""
    if spec.startswith("leg:"):
        name = spec[4:]
        lab = ROOT / "autoresearch" / "cache" / "lab"
        return {r: np.load(lab / f"{name}_r{r}.npy") for r in ALL_REPEATS}
    return load_oof(spec)


def _fit_simplex(P: np.ndarray, y: np.ndarray, reg_l2: float = 30000.0, max_w: float = 0.45) -> np.ndarray:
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
        bounds=[(0.0, max_w)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(res.x, 0.0)
    return w / max(w.sum(), 1e-12)


def fit_tailcal_2p(p: np.ndarray, y: np.ndarray, thr: float = 1400.0, l2_a: float = 10.0, l2_b: float = 10.0) -> tuple[float, float]:
    hinge = np.maximum(p - thr, 0.0)
    n = float(len(y))
    scale = 1e-4

    def obj(ab):
        a, b = ab
        r = y - (a * p + b * hinge)
        return (float(np.mean(r ** 2)) + l2_a * (a - 1.0) ** 2 + l2_b * b ** 2) * scale

    res = minimize(
        obj,
        x0=np.array([1.0, 0.01]),
        method="L-BFGS-B",
        bounds=[(0.985, 1.025), (0.0, 0.045)],
    )
    return float(res.x[0]), float(res.x[1])


def apply_tailcal_2p(p: np.ndarray, a: float, b: float, thr: float = 1400.0) -> np.ndarray:
    return np.maximum(a * p + b * np.maximum(p - thr, 0.0), 0.0)


def fit_tailcal_safe(
    p: np.ndarray,
    y: np.ndarray,
    thr: float = 1400.0,
    l2: float = 200.0,
    b_max: float = 0.012,
) -> tuple[float, float]:
    hinge = np.maximum(p - thr, 0.0)
    scale = 1e-4

    def obj(ab):
        a, b = ab
        r = y - (a * p + b * hinge)
        return (float(np.mean(r ** 2)) + l2 * ((a - 1.0) ** 2 + (b ** 2) * 100.0)) * scale

    res = minimize(
        obj,
        x0=np.array([1.0, 0.004]),
        method="L-BFGS-B",
        bounds=[(0.995, 1.015), (0.0, b_max)],
    )
    return float(res.x[0]), float(res.x[1])


def strictly_nested_4r(
    specs: list[str],
    reg_l2: float = 40000.0,
    max_w: float = 0.25,
    use_tailcal: bool = False,
    thr: float = 1400.0,
    b_max: float = 0.012,
    l2_tc: float = 200.0,
    groups_override: np.ndarray | None = None,
) -> dict:
    """Strictly group-nested 4-repeat CV using P_tr stacked across all repeats (disjoint from va groups)."""
    X_dev, y_dev, g_dev = get_dev_split()
    g_use = g_dev if groups_override is None else groups_override
    oofs = {s: load_any_oof(s) for s in specs}

    nested_raw: dict[int, np.ndarray] = {r: np.empty(len(y_dev), dtype=float) for r in ALL_REPEATS}
    nested_cal: dict[int, np.ndarray] = {r: np.empty(len(y_dev), dtype=float) for r in ALL_REPEATS}
    fold_ws = []

    for r in ALL_REPEATS:
        for tr, va in grouped_folds(g_use, r):
            P_tr = np.vstack([np.column_stack([oofs[s][rr][tr] for s in specs]) for rr in ALL_REPEATS])
            Y_tr = np.tile(y_dev[tr], len(ALL_REPEATS))
            w = _fit_simplex(P_tr, Y_tr, reg_l2=reg_l2, max_w=max_w)
            fold_ws.append(w)
            P_va = np.column_stack([oofs[s][r][va] for s in specs])
            p_va = np.maximum(P_va @ w, 0.0)
            nested_raw[r][va] = p_va
            if use_tailcal:
                a, b = fit_tailcal_safe(np.maximum(P_tr @ w, 0.0), Y_tr, thr=thr, l2=l2_tc, b_max=b_max)
                nested_cal[r][va] = apply_tailcal_2p(p_va, a, b, thr=thr)
            else:
                nested_cal[r][va] = p_va

    metrics = compute_diagnostics(X_dev, y_dev, nested_cal, g_use)
    P_all = np.vstack([np.column_stack([oofs[s][r] for s in specs]) for r in ALL_REPEATS])
    Y_all = np.tile(y_dev, len(ALL_REPEATS))
    w_all = _fit_simplex(P_all, Y_all, reg_l2=reg_l2, max_w=max_w)
    full_w = {s: round(float(w), 6) for s, w in zip(specs, w_all) if w > 1e-4}
    # Normalize rounded weights cleanly to 1.0
    tot_w = sum(full_w.values())
    full_w = {s: round(v / tot_w, 6) for s, v in full_w.items()}
    if use_tailcal:
        raw_all = np.concatenate([nested_raw[r] for r in ALL_REPEATS])
        fa, fb = fit_tailcal_safe(raw_all, Y_all, thr=thr, l2=l2_tc, b_max=b_max)
    else:
        fa, fb = 1.0, 0.0

    return {
        "metrics": metrics,
        "nested_oofs": nested_cal,
        "full_weights": full_w,
        "mean_weights": {s: round(float(w), 4) for s, w in zip(specs, np.mean(fold_ws, axis=0))},
        "tailcal": {"a": round(fa, 4), "b": round(fb, 4), "threshold": thr},
    }


def backward_prune_nested(
    specs: list[str],
    reg_l2: float = 40000.0,
    max_w: float = 0.25,
    min_models: int = 7,
) -> list[str]:
    """Greedy backward elimination optimizing 0.5*(20f_CV + r100) on strictly nested 4r CV."""
    cur = list(specs)
    res_cur = strictly_nested_4r(cur, reg_l2=reg_l2, max_w=max_w, use_tailcal=False)
    best_obj = 0.5 * (res_cur["metrics"]["val_rmse"] + res_cur["metrics"]["rep_means"]["r100"])
    while len(cur) > min_models:
        best_cand = None
        best_cand_obj = best_obj - 0.002
        for s in cur:
            sub = [x for x in cur if x != s]
            r_sub = strictly_nested_4r(sub, reg_l2=reg_l2, max_w=max_w, use_tailcal=False)
            obj = 0.5 * (r_sub["metrics"]["val_rmse"] + r_sub["metrics"]["rep_means"]["r100"])
            if obj < best_cand_obj:
                best_cand_obj = obj
                best_cand = sub
        if best_cand is None:
            break
        cur = best_cand
        best_obj = best_cand_obj
    return cur


def strictly_nested_cv(
    specs: list[str],
    reg_l2: float = 6000.0,
    select_reg_l2: float = 1500.0,
    max_w: float = 0.35,
    prune_min: float = 0.025,
    use_tailcal: bool = True,
    thr: float = 1400.0,
    regime_axis: tuple[str, str] | None = None,
    regime_reg: float = 2000.0,
    groups_override: np.ndarray | None = None,
) -> dict:
    """100% strictly group-nested 20f CV where outer validation groups never leak across meta steps."""
    X_dev, y_dev, g_dev = get_dev_split()
    g_use = g_dev if groups_override is None else groups_override
    oofs = {s: load_any_oof(s) for s in specs}

    # Optional backward-pruning pass using strictly r=0..2 stacked matrix first, OR inside each fold
    nested_raw: dict[int, np.ndarray] = {}
    nested_cal: dict[int, np.ndarray] = {}
    is_abroad = (X_dev["PAISDEST"].astype(str) != "España").to_numpy()

    fold_ws, fold_cals, fold_deltas = [], [], []
    axis_idx = None
    if regime_axis is not None and regime_axis[0] in specs and regime_axis[1] in specs:
        axis_idx = (specs.index(regime_axis[0]), specs.index(regime_axis[1]))  # (mse_resid, tweedie_cat)

    for r in ALL_REPEATS:
        P_r = np.column_stack([oofs[s][r] for s in specs])
        raw_r = np.empty(len(y_dev), dtype=float)
        cal_r = np.empty(len(y_dev), dtype=float)
        for tr, va in grouped_folds(g_use, r):
            w_sel = _fit_simplex(P_r[tr], y_dev[tr], reg_l2=select_reg_l2, max_w=max_w)
            keep = w_sel >= prune_min
            if keep.sum() >= 4:
                w = np.zeros_like(w_sel)
                w[keep] = _fit_simplex(P_r[tr][:, keep], y_dev[tr], reg_l2=reg_l2, max_w=max_w)
            else:
                w = _fit_simplex(P_r[tr], y_dev[tr], reg_l2=reg_l2, max_w=max_w)
            fold_ws.append(w)

            # Out-of-fold predictions on tr (for honest regime transfer + tailcal fitting)
            p_tr_oof = np.empty(len(tr), dtype=float)
            for jtr, jva in grouped_folds(g_use[tr], r, n_folds=4):
                w_sel_in = _fit_simplex(P_r[tr][jtr], y_dev[tr][jtr], reg_l2=select_reg_l2, max_w=max_w)
                k_in = w_sel_in >= prune_min
                if k_in.sum() >= 4:
                    w_in = np.zeros_like(w_sel_in)
                    w_in[k_in] = _fit_simplex(P_r[tr][jtr][:, k_in], y_dev[tr][jtr], reg_l2=reg_l2, max_w=max_w)
                else:
                    w_in = _fit_simplex(P_r[tr][jtr], y_dev[tr][jtr], reg_l2=reg_l2, max_w=max_w)
                p_tr_oof[jva] = P_r[tr][jva] @ w_in

            delta_ab, delta_sp = 0.0, 0.0
            if axis_idx is not None:
                i_mse, i_cat = axis_idx
                diff_tr = P_r[tr, i_mse] - P_r[tr, i_cat]
                res_tr = y_dev[tr] - p_tr_oof
                ab_m = is_abroad[tr]
                # Closed-form 1-DOF ridge-shrunk shift on Abroad (d_ab) and Spain (d_sp)
                for m_mask, set_name in ((ab_m, "ab"), (~ab_m, "sp")):
                    d_vec = diff_tr[m_mask]
                    r_vec = res_tr[m_mask]
                    denom = float(np.sum(d_vec ** 2)) + float(len(d_vec)) * regime_reg * 1e-3 + 1e-6
                    val = float(np.clip(np.dot(d_vec, r_vec) / denom, -0.20, 0.20))
                    if set_name == "ab":
                        delta_ab = val
                    else:
                        delta_sp = val
                fold_deltas.append((delta_sp, delta_ab))
                p_tr_adj = p_tr_oof + np.where(ab_m, delta_ab, delta_sp) * diff_tr
                p_va_raw = (P_r[va] @ w) + np.where(is_abroad[va], delta_ab, delta_sp) * (P_r[va, i_mse] - P_r[va, i_cat])
            else:
                p_tr_adj = p_tr_oof
                p_va_raw = P_r[va] @ w

            raw_r[va] = np.maximum(p_va_raw, 0.0)
            if use_tailcal:
                a, b = fit_tailcal_2p(np.maximum(p_tr_adj, 0.0), y_dev[tr], thr=thr)
                fold_cals.append((a, b))
                cal_r[va] = apply_tailcal_2p(raw_r[va], a, b, thr=thr)
            else:
                fold_cals.append((1.0, 0.0))
                cal_r[va] = raw_r[va]

        nested_raw[r] = raw_r
        nested_cal[r] = cal_r

    metrics = compute_diagnostics(X_dev, y_dev, nested_cal, g_use)
    mean_w = np.mean(fold_ws, axis=0)
    mean_w = mean_w / max(mean_w.sum(), 1e-12)
    keep_final = mean_w >= prune_min
    if keep_final.sum() >= 3:
        sub_specs = [s for s, k in zip(specs, keep_final) if k]
        P_all = np.vstack([np.column_stack([oofs[s][r] for s in sub_specs]) for r in ALL_REPEATS])
        y_all = np.tile(y_dev, len(ALL_REPEATS))
        full_w_sub = _fit_simplex(P_all, y_all, reg_l2=reg_l2 * len(ALL_REPEATS), max_w=max_w)
        full_w = dict(zip(sub_specs, [round(float(x), 4) for x in full_w_sub]))
    else:
        full_w = {s: round(float(w), 4) for s, w in zip(specs, mean_w) if w > 0.005}

    raw_all = np.concatenate([nested_raw[r] for r in ALL_REPEATS])
    full_a, full_b = fit_tailcal_2p(raw_all, np.tile(y_dev, len(ALL_REPEATS)), thr=thr) if use_tailcal else (1.0, 0.0)

    out = {
        "metrics": metrics,
        "nested_oofs": nested_cal,
        "full_weights": full_w,
        "mean_weights": {s: round(float(w), 4) for s, w in zip(specs, mean_w)},
        "tailcal": {"a": round(full_a, 4), "b": round(full_b, 4), "threshold": thr},
    }
    if fold_deltas:
        sp_d, ab_d = np.mean(fold_deltas, axis=0)
        out["regime_transfer"] = {
            "mse_spec": regime_axis[0],
            "cat_spec": regime_axis[1],
            "delta_spain": round(float(sp_d), 4),
            "delta_abroad": round(float(ab_d), 4),
        }
    return out


def slice_report(label: str, oofs_by_r: dict[int, np.ndarray], ref_oofs: dict[int, np.ndarray] | None = None):
    X_dev, y_dev, g_dev = get_dev_split()
    p_pool = np.mean([oofs_by_r[r] for r in ALL_REPEATS], axis=0)
    m_eu = (X_dev["PAISDEST"] == "Resto de Europa").to_numpy()
    m_es = (X_dev["PAISDEST"] == "España").to_numpy()
    m_ab = ~m_es
    m_out = (~m_es) & (~m_eu)
    m_n60 = (X_dev["NPERNOC"].to_numpy() >= 60)
    m_lux = ((X_dev["TRANSPRIN"] == "Crucero") | (X_dev["ALOJAPRIN"] == "Crucero") | X_dev["TRANSPRIN"].astype(str).str.startswith("Embarcación")).to_numpy()
    m_bien = (X_dev["GASTO_BIENDUR"] == "Sí").to_numpy()
    m_p2k = (p_pool >= 2000.0)
    l71 = (m_out & (X_dev["NPERNOC"].to_numpy() >= 14))

    fold_rmses = [rmse(y_dev[va], oofs_by_r[r][va]) for r in ALL_REPEATS for _, va in grouped_folds(g_dev, r)]
    r100 = float(np.mean([rmse(y_dev[va], oofs_by_r[100][va]) for _, va in grouped_folds(g_dev, 100)]))
    print(
        f"{label:32s} | 20f={np.mean(fold_rmses):.2f}±{np.std(fold_rmses, ddof=1):.2f} | r100={r100:.2f} | "
        f"maxF={np.max(fold_rmses):.2f} | pool={rmse(y_dev, p_pool):.2f} | "
        f"ES={rmse(y_dev[m_es], p_pool[m_es]):.1f} EU={rmse(y_dev[m_eu], p_pool[m_eu]):.1f} "
        f"OutEU={rmse(y_dev[m_out], p_pool[m_out]):.1f} p2k={rmse(y_dev[m_p2k], p_pool[m_p2k]):.1f} "
        f"l71={rmse(y_dev[l71], p_pool[l71]):.1f} lux={rmse(y_dev[m_lux], p_pool[m_lux]):.1f} bien={rmse(y_dev[m_bien], p_pool[m_bien]):.1f}"
    )
    if ref_oofs is not None:
        ref_f = [rmse(y_dev[va], ref_oofs[r][va]) for r in ALL_REPEATS for _, va in grouped_folds(g_dev, r)]
        wins = sum(a < b for a, b in zip(fold_rmses, ref_f))
        ref_pool = np.mean([ref_oofs[r] for r in ALL_REPEATS], axis=0)
        lo, hi = paired_bootstrap_ci(g_dev, (y_dev - ref_pool) ** 2, (y_dev - p_pool) ** 2)
        diff_pool = rmse(y_dev, p_pool) - rmse(y_dev, ref_pool)
        print(f"  -> vs ref: fold wins={wins}/20, pooled diff={diff_pool:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])")


def reconstruct_v24_grand() -> dict[int, np.ndarray]:
    rec = json.loads((RECIPES_DIR / "v24_lean6_tailcal.json").read_text())
    v24_raw = {r: np.zeros(len(load_oof(rec["members"][0]["run_id"])[0])) for r in ALL_REPEATS}
    for m in rec["members"]:
        o = load_oof(m["run_id"])
        for r in ALL_REPEATS:
            v24_raw[r] += float(m["weight"]) * o[r]
    v24_2p = {r: apply_tailcal_2p(p, 1.0068, 0.0058, 1400.0) for r, p in v24_raw.items()}
    leg_w = {
        "leg:payer_sqrt_forensic_lgb": 0.2351,
        "leg:cat_d4_sqrt_forensic_tw16_a03": 0.1697,
        "leg:cat_d4_tailfeat_sqrt_tw16_a03": 0.1212,
        "leg:cat_d4_v3_tailfeat_tw16": 0.1057,
        "leg:xgb_geo_v3_lowmc_tw17": 0.1435,
        "leg:lgb_d4_sqrt_forensic_tw125_a02": 0.1363,
        "leg:cat_d3_v3_nightly_lux_tw17": 0.0885,
    }
    leg_raw = {r: np.zeros_like(v24_raw[r]) for r in ALL_REPEATS}
    for sp, w in leg_w.items():
        o = load_any_oof(sp)
        for r in ALL_REPEATS:
            leg_raw[r] += w * o[r]
    leg_2p = {r: apply_tailcal_2p(p, 1.0074, 0.0103, 1400.0) for r, p in leg_raw.items()}
    return {r: 0.45 * v24_2p[r] + 0.55 * leg_2p[r] for r in ALL_REPEATS}


def run_v26_evaluation(freeze: bool = False):
    X_dev, y_dev, g_dev = get_dev_split()
    no_tv_cols = [c for c in X_dev.columns if c != "TIPOVIAJ"]
    g_no_tv = make_groups(X_dev[no_tv_cols])

    rec24 = json.loads((RECIPES_DIR / "v24_lean6_tailcal.json").read_text())
    v24_ids = [m["run_id"] for m in rec24["members"]]
    leg5_verified = [
        "leg:payer_sqrt_forensic_lgb",
        "leg:cat_d4_sqrt_forensic_tw16_a03",
        "leg:cat_d4_tailfeat_sqrt_tw16_a03",
        "leg:cat_d4_v3_tailfeat_tw16",
        "leg:xgb_geo_v3_lowmc_tw17",
    ]
    leg7 = leg5_verified + [
        "leg:lgb_d4_sqrt_forensic_tw125_a02",
        "leg:cat_d3_v3_nightly_lux_tw17",
    ]
    res_v24_ref = strictly_nested_4r(v24_ids + leg7, reg_l2=20000.0, max_w=0.25, use_tailcal=False)
    ref_oofs = res_v24_ref["nested_oofs"]
    print("=== STRICTLY NESTED APPLES-TO-APPLES REFERENCE ===")
    slice_report("v24_grand_pool (nest, reg=20k)", ref_oofs)

    # Strong curated src candidate pool (excluding weak 162-166 models)
    v26_specs = sorted(p.stem for p in OOF_DIR.glob("v26_s4_*.npz"))
    curated_src_pool = [
        s for s in (
            "v25_s4_lgb_resid_gam085", "v26_s4_lgb_resid_gam110",
            "v25_s4_lgb_nightly_gam06_disag", "v26_s4_lgb_nightly_gam090_disag",
            "v25_s4_lgb_pow25", "v25_s4_lgb_sqrt_tw125", "v25_s4_lgb_payer_pure_w10",
            "v25_s4_cat_d3_hessian", "v25_s4_cat_d4_hte_noprior",
            "v26_s4_cat_d3_hte_noprior", "v26_s4_cat_d3_tw135",
            "v26_s4_cat_d3_hte_noprior_tw135", "v26_s4_cat_d3_zte_noprior",
            "v25_s4_xgb_resid_gam05_gpu", "v26_s4_xgb_d5_resid_gam085_gpu",
        ) if (OOF_DIR / f"{s}.npz").exists()
    ]
    print(f"\n=== ALL INDIVIDUAL v26_s4 MODELS ({len(v26_specs)}) ===")
    for s in v26_specs:
        slice_report(s, load_any_oof(s))

    best_src_res, best_src_cfg = None, None
    best_uni_res, best_uni_cfg = None, None

    for reg_l2 in (15000.0, 30000.0, 50000.0, 80000.0):
        for max_w in (0.25, 0.35):
            pruned_src = backward_prune_nested(curated_src_pool, reg_l2=reg_l2, max_w=max_w, min_models=7)
            r_s = strictly_nested_4r(pruned_src, reg_l2=reg_l2, max_w=max_w, use_tailcal=False)
            obj_s = 0.5 * (r_s["metrics"]["val_rmse"] + r_s["metrics"]["rep_means"]["r100"])
            if best_src_res is None or obj_s < best_src_cfg[0]:
                best_src_res = r_s
                best_src_cfg = (obj_s, reg_l2, max_w, pruned_src)

            uni_cand = list(dict.fromkeys(pruned_src + leg5_verified))
            pruned_uni = backward_prune_nested(uni_cand, reg_l2=reg_l2, max_w=max_w, min_models=9)
            r_u = strictly_nested_4r(pruned_uni, reg_l2=reg_l2, max_w=max_w, use_tailcal=False)
            obj_u = 0.5 * (r_u["metrics"]["val_rmse"] + r_u["metrics"]["rep_means"]["r100"])
            if best_uni_res is None or obj_u < best_uni_cfg[0]:
                best_uni_res = r_u
                best_uni_cfg = (obj_u, reg_l2, max_w, pruned_uni)

    _, s_reg, s_mw, s_specs = best_src_cfg
    _, u_reg, u_mw, u_specs = best_uni_cfg
    print(f"\n=== WINNING v26_src_pure (reg={int(s_reg)}, max_w={s_mw}, k={len(s_specs)}) ===")
    slice_report("v26_src_pure (tailcal=OFF)", best_src_res["nested_oofs"], ref_oofs)
    src_tc = strictly_nested_4r(s_specs, reg_l2=s_reg, max_w=s_mw, use_tailcal=True)
    slice_report("v26_src_pure (tailcal=SAFE)", src_tc["nested_oofs"], ref_oofs)
    s_keep_tc = (
        src_tc["metrics"]["val_rmse"] < best_src_res["metrics"]["val_rmse"]
        and src_tc["metrics"]["rep_means"]["r100"] < best_src_res["metrics"]["rep_means"]["r100"]
    )
    src_win = src_tc if s_keep_tc else best_src_res
    src_89 = strictly_nested_4r(s_specs, reg_l2=s_reg, max_w=s_mw, use_tailcal=s_keep_tc, groups_override=g_no_tv)
    print(f"  Selected tailcal={s_keep_tc} {src_win['tailcal']} | 89-col nested 20f={src_89['metrics']['val_rmse']:.2f} r100={src_89['metrics']['rep_means']['r100']:.2f}")
    print("  weights:", src_win["full_weights"])

    print(f"\n=== WINNING v26_grand (reg={int(u_reg)}, max_w={u_mw}, k={len(u_specs)}) ===")
    slice_report("v26_grand (tailcal=OFF)", best_uni_res["nested_oofs"], ref_oofs)
    uni_tc = strictly_nested_4r(u_specs, reg_l2=u_reg, max_w=u_mw, use_tailcal=True)
    slice_report("v26_grand (tailcal=SAFE)", uni_tc["nested_oofs"], ref_oofs)
    u_keep_tc = (
        uni_tc["metrics"]["val_rmse"] < best_uni_res["metrics"]["val_rmse"]
        and uni_tc["metrics"]["rep_means"]["r100"] < best_uni_res["metrics"]["rep_means"]["r100"]
    )
    uni_win = uni_tc if u_keep_tc else best_uni_res
    uni_89 = strictly_nested_4r(u_specs, reg_l2=u_reg, max_w=u_mw, use_tailcal=u_keep_tc, groups_override=g_no_tv)
    print(f"  Selected tailcal={u_keep_tc} {uni_win['tailcal']} | 89-col nested 20f={uni_89['metrics']['val_rmse']:.2f} r100={uni_89['metrics']['rep_means']['r100']:.2f}")
    print("  weights:", uni_win["full_weights"])

    if freeze:
        reg_models = v21_model_registry(include_foreign_born=True)
        def _to_reg_key(run_id: str) -> str:
            return run_id.replace("_s4_", "_")

        src_recipe = {
            "recipe_name": "v26_src_pure",
            "cv_metrics": src_win["metrics"],
            "tailcal": src_win["tailcal"],
            "members": [
                {
                    "run_id": rid,
                    "weight": w,
                    "model_family": reg_models[_to_reg_key(rid)][0],
                    "config": asdict(reg_models[_to_reg_key(rid)][1]),
                }
                for rid, w in src_win["full_weights"].items()
            ],
        }
        (RECIPES_DIR / "v26_src_pure.json").write_text(json.dumps(src_recipe, indent=2), encoding="utf-8")

        src_sub = {k: v for k, v in uni_win["full_weights"].items() if not k.startswith("leg:")}
        leg_sub = {k[4:]: v for k, v in uni_win["full_weights"].items() if k.startswith("leg:")}
        w_src = round(sum(src_sub.values()), 6)
        w_leg = round(sum(leg_sub.values()), 6)
        grand_recipe = {
            "recipe_name": "v26_grand",
            "cv_metrics": uni_win["metrics"],
            "tailcal": uni_win["tailcal"],
            "w_src": w_src,
            "w_leg": w_leg,
            "src_members_normalized": {k: round(v / max(w_src, 1e-12), 6) for k, v in src_sub.items()},
            "leg_members_normalized": {k: round(v / max(w_leg, 1e-12), 6) for k, v in leg_sub.items()},
            "members": [
                {
                    "run_id": rid,
                    "weight": round(w / max(w_src, 1e-12), 6),
                    "model_family": reg_models[_to_reg_key(rid)][0],
                    "config": asdict(reg_models[_to_reg_key(rid)][1]),
                }
                for rid, w in src_sub.items()
            ],
        }
        (RECIPES_DIR / "v26_grand.json").write_text(json.dumps(grand_recipe, indent=2), encoding="utf-8")
        print(f"\nFroze {RECIPES_DIR / 'v26_src_pure.json'} and {RECIPES_DIR / 'v26_grand.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reg-l2", type=float, default=6000.0)
    parser.add_argument("--select-reg-l2", type=float, default=1500.0)
    parser.add_argument("--prune-min", type=float, default=0.025)
    parser.add_argument("--save-prefix", type=str, default="v25")
    parser.add_argument("--v26", action="store_true", help="Run clean 4r strictly-nested v26 evaluation & sweep")
    parser.add_argument("--freeze", action="store_true", help="Freeze winning v26 recipes to experiments/recipes/")
    args = parser.parse_args()

    if args.v26:
        run_v26_evaluation(freeze=args.freeze)
        return

    X_dev, y_dev, g_dev = get_dev_split()
    no_tv_cols = [c for c in X_dev.columns if c != "TIPOVIAJ"]
    g_no_tv = make_groups(X_dev[no_tv_cols])

    ref_grand = reconstruct_v24_grand()
    print("=== REFERENCE BASELINE ===")
    slice_report("v24_grand (ref)", ref_grand)

    v25_specs = sorted(p.stem for p in OOF_DIR.glob("v25_s4_*.npz"))
    print(f"\n=== INDIVIDUAL v25_s4 MODELS ({len(v25_specs)} cached) ===")
    for s in v25_specs:
        slice_report(s, load_any_oof(s))

    src_pool = v25_specs + [
        rid for rid in ("v23_s4_cat_d4_hte_noprior", "v24_s4_lgb_payer_pure_w10", "v24_s4_xgb_pure_lowmc_gpu")
        if (OOF_DIR / f"{rid}.npz").exists()
    ]
    res_src = strictly_nested_cv(
        src_pool, reg_l2=args.reg_l2, select_reg_l2=args.select_reg_l2, max_w=0.35, prune_min=args.prune_min, use_tailcal=True
    )
    print("\n=== PURE src/ v25 CHAMPION (strictly nested) ===")
    slice_report(f"v25_src_pure (reg={int(args.reg_l2)})", res_src["nested_oofs"], ref_grand)
    print("  weights:", res_src["full_weights"], "tailcal:", res_src["tailcal"])

    leg7 = [
        "leg:payer_sqrt_forensic_lgb",
        "leg:cat_d4_sqrt_forensic_tw16_a03",
        "leg:cat_d4_tailfeat_sqrt_tw16_a03",
        "leg:cat_d4_v3_tailfeat_tw16",
        "leg:xgb_geo_v3_lowmc_tw17",
        "leg:lgb_d4_sqrt_forensic_tw125_a02",
        "leg:cat_d3_v3_nightly_lux_tw17",
    ]
    unified_pool = v25_specs + leg7
    res_uni = strictly_nested_cv(
        unified_pool, reg_l2=args.reg_l2, select_reg_l2=args.select_reg_l2, max_w=0.30, prune_min=args.prune_min, use_tailcal=True
    )
    print("\n=== UNIFIED v25 GRAND CHAMPION (strictly nested) ===")
    slice_report(f"v25_unified_grand (reg={int(args.reg_l2)})", res_uni["nested_oofs"], ref_grand)
    print("  weights:", res_uni["full_weights"], "tailcal:", res_uni["tailcal"])

    # Verify 89-col (TIPOVIAJ-grouped) CV
    res_89 = strictly_nested_cv(
        unified_pool, reg_l2=args.reg_l2, select_reg_l2=args.select_reg_l2, max_w=0.30, prune_min=args.prune_min, use_tailcal=True, groups_override=g_no_tv
    )
    print(f"  89-col (no-TIPOVIAJ) strictly nested 20f CV: {res_89['metrics']['val_rmse']:.2f} +/- {res_89['metrics']['fold_sd']:.2f} (r100={res_89['metrics']['rep_means']['r100']:.2f})")

    # Test 1-DOF shrunk Spain/Abroad transfer between v25_s4_lgb_resid_gam085 and top Tweedie CatBoost
    cat_cand = "v25_s4_cat_d4_hessian" if "v25_s4_cat_d4_hessian" in unified_pool else "leg:cat_d4_sqrt_forensic_tw16_a03"
    mse_cand = "v25_s4_lgb_resid_gam05" if "v25_s4_lgb_resid_gam05" in unified_pool else "v25_s4_lgb_resid_gam085"
    res_reg = strictly_nested_cv(
        unified_pool, reg_l2=args.reg_l2, select_reg_l2=args.select_reg_l2, max_w=0.30, prune_min=args.prune_min, use_tailcal=True,
        regime_axis=(mse_cand, cat_cand), regime_reg=2000.0,
    )
    print("\n=== + 1-DOF SHRUNK SPAIN/ABROAD REGIME TRANSFER ===")
    slice_report("v25_unified + regime_tx", res_reg["nested_oofs"], ref_grand)
    print("  transfer:", res_reg.get("regime_transfer"), "tailcal:", res_reg["tailcal"])


if __name__ == "__main__":
    main()
