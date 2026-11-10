"""Train/test RMSE statistics and output statistics for a KNN model version.

For every fold of the repeated grouped CV (same folds as prepare.evaluate) we
score the model twice:
- train RMSE: predictions on the fold's own training rows (in-sample),
- test RMSE:  predictions on the held-out fold (out-of-sample).
Then we summarise both over the 15 fits (min, Q1, median, mean, Q3, max, sd)
and compare the distribution of the predictions with the real target.

Any past version of the model can be scored: its train.py is read from git.

Usage (from the repo root):
    uv run autoresearch/stats.py                  # current train.py
    uv run autoresearch/stats.py --commit ac8af8f # train.py as of that commit
Writes autoresearch/stats/<commit>.md and updates autoresearch/stats/summary.md.
"""

import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import prepare

STATS_DIR = prepare.ROOT / "autoresearch" / "stats"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=prepare.ROOT, text=True).strip()


def load_model(commit):
    """Import train.py as of `commit`, or the working copy if commit is None."""
    if commit is None:
        # Label the working copy with the last commit that changed the model.
        commit = git("log", "-1", "--format=%h", "--", "autoresearch/train.py")
        if git("status", "--porcelain", "--", "autoresearch/train.py"):
            commit += "-dirty"
        path = prepare.ROOT / "autoresearch" / "train.py"
    else:
        commit = git("rev-parse", "--short", commit)
        path = Path(tempfile.mkdtemp()) / f"train_{commit}.py"
        path.write_text(git("show", f"{commit}:autoresearch/train.py"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"train_{commit}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, commit


def describe(values):
    """The summary statistics asked for in class."""
    v = np.asarray(values, dtype=float)
    return {"min": v.min(), "Q1": np.percentile(v, 25), "mediana": np.median(v),
            "mitjana": v.mean(), "Q3": np.percentile(v, 75), "max": v.max(),
            "sd": v.std(ddof=1)}


def to_markdown(df, index=True):
    """Minimal markdown table (avoids adding the tabulate dependency)."""
    df = df.reset_index() if index else df
    cell = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fit_predict_both(fit_predict, X_tr, y_tr, X_va):
    """One fit, predictions for the training rows and the validation rows.
    Preprocessing and metrics are fitted on X_tr only, so querying X_tr too
    does not leak anything from X_va."""
    p = np.asarray(fit_predict(X_tr, y_tr, pd.concat([X_tr, X_va])), dtype=float)
    return p[:len(X_tr)], p[len(X_tr):]


def update_summary(row):
    """One row per model version, so versions can be compared side by side."""
    path = STATS_DIR / "summary.csv"
    summary = pd.read_csv(path, dtype={"commit": str}) if path.exists() else pd.DataFrame()
    if len(summary):
        summary = summary[summary["commit"] != row["commit"]]
    summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    summary.to_csv(path, index=False)
    (STATS_DIR / "summary.md").write_text("\n".join([
        "# Comparació de versions del model (€)",
        "",
        "Una fila per versió, generada amb `uv run autoresearch/stats.py --commit <hash>`.",
        "Detall de cada versió a `<commit>.md`. RMSE = mitjana ± sd sobre els 15 ajustos del CV.",
        "",
        to_markdown(summary, index=False),
        "",
    ]), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", help="score train.py as of this git commit")
    args = ap.parse_args()
    model, commit = load_model(args.commit)
    fit_predict = model.fit_predict
    torch.manual_seed(prepare.SEED)

    X, y, groups, is_lock = prepare._split()
    Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]

    rows, oof = [], np.zeros((prepare.N_REPEATS, len(yd)))
    for r in range(prepare.N_REPEATS):
        for f, (tr, va) in enumerate(prepare._folds(gd, r)):
            p_tr, p_va = fit_predict_both(fit_predict, Xd.iloc[tr], yd[tr], Xd.iloc[va])
            oof[r, va] = p_va
            rows.append({"repeticio": r, "fold": f,
                         "rmse_train": prepare.rmse(yd[tr], p_tr),
                         "rmse_test": prepare.rmse(yd[va], p_va)})
            print(f"repeat {r} fold {f}: train {rows[-1]['rmse_train']:.2f}  "
                  f"test {rows[-1]['rmse_test']:.2f}", flush=True)
    folds = pd.DataFrame(rows)
    rmse_stats = pd.DataFrame({"RMSE train": describe(folds["rmse_train"]),
                               "RMSE test": describe(folds["rmse_test"])}).T

    # Final model: fit on the full train.csv, predict train (in-sample) and Kaggle test.
    ids, Xt = prepare.load_test()
    X_all, y_all = prepare.load_train()
    p_all, p_test = fit_predict_both(fit_predict, X_all, y_all, Xt)
    output_stats = pd.DataFrame({
        "Y real (train.csv)": describe(y_all),
        "Y predita train (in-sample)": describe(p_all),
        "Y predita CV (out-of-fold, rep. 0)": describe(oof[0]),
        "Y predita test Kaggle": describe(p_test),
    }).T

    STATS_DIR.mkdir(exist_ok=True)
    report = "\n".join([
        f"# Estadístiques del model, versió `{commit}`",
        "",
        f"Generat amb `uv run autoresearch/stats.py --commit {commit}`.",
        f"CV agrupat {prepare.N_FOLDS}-fold × {prepare.N_REPEATS} repeticions sobre el dev "
        f"({len(yd)} files; el lockbox no es fa servir).",
        "",
        "## RMSE train i test (€), sobre els 15 ajustos",
        "",
        to_markdown(rmse_stats.rename_axis("")),
        "",
        f"RMSE train amb tot `train.csv` (in-sample): {prepare.rmse(y_all, p_all):.2f} €",
        "",
        "## Estadístiques de l'output (€)",
        "",
        to_markdown(output_stats.rename_axis("")),
        "",
        "## RMSE per fold (€)",
        "",
        to_markdown(folds, index=False),
        "",
    ])
    (STATS_DIR / f"{commit}.md").write_text(report, encoding="utf-8")
    print(report)

    tr_, te_ = folds["rmse_train"], folds["rmse_test"]
    update_summary({
        "commit": commit,
        "rmse_train": f"{tr_.mean():.2f} ± {tr_.std(ddof=1):.2f}",
        "rmse_test": f"{te_.mean():.2f} ± {te_.std(ddof=1):.2f}",
        "rmse_test_min": round(te_.min(), 2), "rmse_test_max": round(te_.max(), 2),
        "pred_test_min": round(p_test.min(), 2), "pred_test_mitjana": round(p_test.mean(), 2),
        "pred_test_max": round(p_test.max(), 2), "pred_test_sd": round(p_test.std(ddof=1), 2),
    })


if __name__ == "__main__":
    main()
