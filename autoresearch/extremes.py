"""Experiment: a "filter" for extreme trips on top of a model version.

The KNN averages neighbours, so it compresses the extremes (it never predicts
the most expensive trips). Following the teacher's suggestion we post-process
the trips the model flags as extreme: predicted spend above the 90th
percentile of the real spend in the training fold.

Variants, all scored on the same folds in one run (paired comparison):
- base:        the model as it is.
- calib_lineal (option 1a): y = a + b * pred for every trip, a and b fitted on
               out-of-fold predictions of an inner CV inside the training fold.
- calib_cua    (option 1b): only extreme trips are stretched,
               pred + b * (pred - t) for pred > t, b from the same inner OOF.
- k_petit      (option 2): extreme trips take the prediction of the same model
               with a smaller k (less averaging, so less compression).

Everything is fitted on the training fold only (no leakage).

Usage (from the repo root):
    uv run autoresearch/extremes.py --commit ac8af8f --repeats 1
Writes autoresearch/stats/extremes_<commit>.md.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

import prepare
from stats import STATS_DIR, VERSIONS, describe, load_model, to_markdown

TAIL_QUANTILE = 0.90   # "extreme" = predicted above this quantile of real train spend
K_SMALL = 5            # k used for extreme trips in option 2
INNER_FOLDS = 5        # inner CV used to learn the calibration


def inner_oof(model, X, y):
    """Out-of-fold predictions on the training fold (grouped like the outer CV)."""
    X = X.reset_index(drop=True)
    oof = np.zeros(len(y))
    groups = prepare.make_groups(X)
    for tr, va in prepare._folds(groups, repeat=99):
        oof[va] = model.fit_predict(X.iloc[tr], y[tr], X.iloc[va])
    return oof


def fit_variants(model, X_tr, y_tr, X_va):
    """Predictions of every variant for X_va, fitted on (X_tr, y_tr) only."""
    t = np.quantile(y_tr, TAIL_QUANTILE)
    oof = inner_oof(model, X_tr, y_tr)
    b_lin, a_lin = np.polyfit(oof, y_tr, 1)
    tail = oof > t
    excess = oof[tail] - t
    b_tail = max(0.0, float(excess @ (y_tr[tail] - oof[tail]) / (excess @ excess)))

    base = model.fit_predict(X_tr, y_tr, X_va)
    k_default = model.K
    model.K = K_SMALL
    small = model.fit_predict(X_tr, y_tr, X_va)
    model.K = k_default

    extreme = base > t
    preds = {
        "base": base,
        "calib_lineal": np.clip(a_lin + b_lin * base, 0, None),
        "calib_cua": np.where(extreme, base + b_tail * (base - t), base),
        "k_petit": np.where(extreme, small, base),
    }
    params = {"t": t, "a_lin": a_lin, "b_lin": b_lin, "b_tail": b_tail,
              "n_extreme": int(extreme.sum())}
    return preds, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="ac8af8f")
    ap.add_argument("--repeats", type=int, default=1, help="CV repeats (max 3)")
    args = ap.parse_args()
    model, commit = load_model(args.commit)
    torch.manual_seed(prepare.SEED)
    t0 = time.time()

    X, y, groups, is_lock = prepare._split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]

    rows, params, extreme_rows = [], [], []
    for r in range(args.repeats):
        for f, (tr, va) in enumerate(prepare._folds(gd, r)):
            preds, p = fit_variants(model, Xd.iloc[tr], yd[tr], Xd.iloc[va])
            params.append({"repeticio": r, "fold": f, **p})
            # RMSE on all validation trips and on the truly expensive ones (real y > t).
            real_extreme = yd[va] > p["t"]
            for name, pred in preds.items():
                rows.append({"repeticio": r, "fold": f, "variant": name,
                             "rmse": prepare.rmse(yd[va], pred),
                             "rmse_extrems": prepare.rmse(yd[va][real_extreme], pred[real_extreme]),
                             "pred_max": pred.max()})
            print(f"repeat {r} fold {f}: " + "  ".join(
                f"{row['variant']} {row['rmse']:.2f}" for row in rows[-len(preds):]), flush=True)

    res = pd.DataFrame(rows)
    order = ["base", "calib_lineal", "calib_cua", "k_petit"]
    base_rmse = res[res["variant"] == "base"].set_index(["repeticio", "fold"])["rmse"]
    summary = []
    for name in order:
        v = res[res["variant"] == name]
        diff = v.set_index(["repeticio", "fold"])["rmse"] - base_rmse
        summary.append({"variant": name, "RMSE test": v["rmse"].mean(),
                        "sd": v["rmse"].std(ddof=1),
                        "diferència vs base": diff.mean(),
                        "folds que millora": f"{int((diff < 0).sum())}/{len(diff)}",
                        "RMSE viatges cars (y > P90)": v["rmse_extrems"].mean(),
                        "predicció max": v["pred_max"].mean()})
    summary = pd.DataFrame(summary)
    detail = pd.DataFrame({name: describe(res[res["variant"] == name]["rmse"])
                           for name in order}).T

    name = VERSIONS.get(commit, (commit,))[0]
    report = "\n".join([
        f"# Filtre per a casos extrems sobre {name} (`{commit}`)",
        "",
        "Suggeriment del professor: després del model, tractar a part els casos extrems.",
        f"Cas extrem = predicció per sobre del percentil {TAIL_QUANTILE:.0%} de la despesa real "
        "del train del fold. Tot s'ajusta només amb el train del fold (sense fuita).",
        "",
        "- **base**: el model tal com és.",
        "- **calib_lineal** (opció 1a): `y = a + b · predicció` per a tots els viatges; a i b "
        f"s'aprenen amb prediccions out-of-fold d'un CV intern de {INNER_FOLDS} folds dins del train.",
        "- **calib_cua** (opció 1b): només els casos extrems s'estiren, "
        "`predicció + b · (predicció − t)`; b del mateix CV intern.",
        f"- **k_petit** (opció 2): els casos extrems fan servir un KNN amb k = {K_SMALL} "
        f"(en lloc de {model.K}): menys mitjana, menys compressió.",
        "",
        f"CV agrupat 5-fold × {args.repeats} repetició/ns, mateixos folds per a totes les variants. "
        "Regla del projecte: un canvi es queda si millora com a mínim 0,5 €.",
        "",
        "## Resultat",
        "",
        to_markdown(summary, index=False),
        "",
        "## RMSE test per variant (min, Q1, mediana, mitjana, Q3, max, sd)",
        "",
        to_markdown(detail.rename_axis("")),
        "",
        "## Paràmetres apresos per fold",
        "",
        to_markdown(pd.DataFrame(params), index=False),
        "",
        "## RMSE per fold",
        "",
        to_markdown(res.pivot_table(index=["repeticio", "fold"], columns="variant",
                                    values="rmse")[order].reset_index(), index=False),
        "",
        f"Generat amb `uv run autoresearch/extremes.py --commit {commit} --repeats {args.repeats}` "
        f"({time.time() - t0:.0f} s).",
        "",
    ])
    STATS_DIR.mkdir(exist_ok=True)
    (STATS_DIR / f"extremes_{commit}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
