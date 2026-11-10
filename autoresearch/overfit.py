"""Experiment: variance-reducing variants of the final model, paired on the same folds.

Variants (all still KNN):
- v7, v5:          the final model (9f9fc11) and the chosen one (ac8af8f) as they are.
- mitjana_v5_v7 (A): average of the two predictions (an ensemble of two KNNs).
- v7_bags18     (B): 18 learned metrics instead of 9 (more bagging).
- v7_k30        (C): stage-1 k = 30 instead of 20 (smoother).
- v7_400passos  (D): 400 metric-learning steps instead of 800 (early stopping).
- v7_etapa2_05  (E): stage-2 residual correction x 0.5 instead of x 1.0.
- mitjana_v5_v7bags18 (A+B): average of v5 and v7_bags18.

For each variant we report test RMSE (held-out fold) and train RMSE (in-sample),
so the train-test gap can be compared too.

Usage (from the repo root):
    uv run autoresearch/overfit.py --repeats 1
    uv run autoresearch/overfit.py --repeats 3 --variants v7_bags18 mitjana_v5_v7bags18 --out overfit_confirm
Writes autoresearch/stats/<out>.md.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

import prepare
from stats import STATS_DIR, describe, fit_predict_both, load_model, to_markdown

# name -> (commit, module overrides)
VARIANTS = {
    "v7": ("9f9fc11", {}),
    "v5": ("ac8af8f", {}),
    "v7_bags18": ("9f9fc11", {"N_METRICS": 18}),
    "v7_k30": ("9f9fc11", {"K": 30}),
    "v7_400passos": ("9f9fc11", {"N_STEPS": 400}),
    "v7_etapa2_05": ("9f9fc11", {"RESID_SHRINK": 0.5}),
}
# Ensembles: name -> the two variants whose predictions are averaged.
ENSEMBLES = {
    "mitjana_v5_v7": ("v5", "v7"),
    "mitjana_v5_v7bags18": ("v5", "v7_bags18"),
}
DESCRIPTION = {
    "v7": "Model final (7) tal com és",
    "v5": "Model triat (5) tal com és",
    "mitjana_v5_v7": "A. Mitjana de les prediccions de v5 i v7",
    "v7_bags18": "B. v7 amb 18 distàncies apreses (en lloc de 9)",
    "v7_k30": "C. v7 amb k = 30 (en lloc de 20)",
    "v7_400passos": "D. v7 amb 400 passos (en lloc de 800)",
    "v7_etapa2_05": "E. v7 amb correcció d'etapa 2 × 0,5 (en lloc de 1)",
    "mitjana_v5_v7bags18": "A+B. Mitjana de v5 i v7 amb 18 distàncies",
}


def run_variant(model, overrides, X_tr, y_tr, X_va):
    """Fit one variant with temporary module overrides; restore them afterwards."""
    saved = {k: getattr(model, k) for k in overrides}
    for k, v in overrides.items():
        setattr(model, k, v)
    try:
        return fit_predict_both(model.fit_predict, X_tr, y_tr, X_va)
    finally:
        for k, v in saved.items():
            setattr(model, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1, help="CV repeats (max 3)")
    ap.add_argument("--variants", nargs="+", default=list(DESCRIPTION),
                    help="variants and ensembles to score (v7 is always included)")
    ap.add_argument("--out", default="overfit", help="report name in autoresearch/stats/")
    args = ap.parse_args()
    wanted = set(args.variants) | {"v7"}
    wanted |= {part for e in wanted & set(ENSEMBLES) for part in ENSEMBLES[e]}
    variants = {n: v for n, v in VARIANTS.items() if n in wanted}
    models = {c: load_model(c)[0] for c in {c for c, _ in variants.values()}}
    torch.manual_seed(prepare.SEED)
    t0 = time.time()

    X, y, groups, is_lock = prepare._split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]

    rows = []
    for r in range(args.repeats):
        for f, (tr, va) in enumerate(prepare._folds(gd, r)):
            preds = {name: run_variant(models[c], ov, Xd.iloc[tr], yd[tr], Xd.iloc[va])
                     for name, (c, ov) in variants.items()}
            for name, (a, b) in ENSEMBLES.items():
                if name in wanted:
                    preds[name] = tuple((pa + pb) / 2 for pa, pb in zip(preds[a], preds[b]))
            for name, (p_tr, p_va) in preds.items():
                rows.append({"repeticio": r, "fold": f, "variant": name,
                             "rmse_train": prepare.rmse(yd[tr], p_tr),
                             "rmse_test": prepare.rmse(yd[va], p_va)})
            print(f"repeat {r} fold {f}: " + "  ".join(
                f"{row['variant']} {row['rmse_test']:.2f}" for row in rows[-len(preds):]),
                flush=True)

    res = pd.DataFrame(rows)
    order = [n for n in DESCRIPTION if n in wanted]
    ref = res[res["variant"] == "v7"].set_index(["repeticio", "fold"])["rmse_test"]
    summary = []
    for name in order:
        v = res[res["variant"] == name]
        diff = v.set_index(["repeticio", "fold"])["rmse_test"] - ref
        summary.append({"variant": DESCRIPTION[name],
                        "RMSE test": v["rmse_test"].mean(), "sd test": v["rmse_test"].std(ddof=1),
                        "RMSE train": v["rmse_train"].mean(),
                        "gap test − train": (v["rmse_test"] - v["rmse_train"]).mean(),
                        "diferència vs v7": diff.mean(),
                        "folds que millora vs v7": f"{int((diff < 0).sum())}/{len(diff)}"})
    detail = pd.DataFrame({DESCRIPTION[n]: describe(res[res["variant"] == n]["rmse_test"])
                           for n in order}).T

    report = "\n".join([
        "# Proves per reduir el sobreajust",
        "",
        "Variants que redueixen la variància, totes KNN, comparades sobre els mateixos folds.",
        f"CV agrupat 5-fold × {args.repeats} repetició/ns. Referència: model final v7 (`9f9fc11`). "
        "Regla del projecte: un canvi es queda si millora com a mínim 0,5 € el test.",
        "",
        "Nota: en un KNN el RMSE train és artificialment baix (cada viatge és el seu propi veí), "
        "per això el criteri és el RMSE test, no el gap.",
        "",
        "## Resultat",
        "",
        to_markdown(pd.DataFrame(summary), index=False),
        "",
        "## RMSE test per variant (min, Q1, mediana, mitjana, Q3, max, sd)",
        "",
        to_markdown(detail.rename_axis("")),
        "",
        "## RMSE test per fold",
        "",
        to_markdown(res.pivot_table(index=["repeticio", "fold"], columns="variant",
                                    values="rmse_test")[order].reset_index(), index=False),
        "",
        f"Generat amb `uv run autoresearch/overfit.py --repeats {args.repeats} "
        f"--variants {' '.join(args.variants)} --out {args.out}` "
        f"({time.time() - t0:.0f} s).",
        "",
    ])
    STATS_DIR.mkdir(exist_ok=True)
    (STATS_DIR / f"{args.out}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
