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

# Readable name and public Kaggle RMSE of each version, in chronological order (NOTES.md).
VERSIONS = {
    "5a4c657": ("1. KNN de partida (baseline)", None),
    "4dbec06": ("2. VDM + 3 distàncies apreses", 206.47),
    "0f0931d": ("3. + nucli gaussià", 195.42),
    "1b83f98": ("4. + trams de nits", 194.96),
    "ac8af8f": ("5. + segona etapa (residus)", 188.04),
    "a251c06": ("6. + distància pròpia a l'etapa 2, k = 20", 192.17),
    "9f9fc11": ("7. Model final (simplificat)", 190.61),
}
FINAL = "9f9fc11"
CHOSEN = "ac8af8f"   # model the team presents (best public Kaggle)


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
    render_summary(summary)


def render_summary(summary):
    """summary.md: versions in chronological order, with names and markers."""
    order = list(VERSIONS)
    summary = summary.iloc[summary["commit"].map(
        lambda c: order.index(c) if c in order else len(order)).argsort()]
    kaggle = {c: score for c, (_, score) in VERSIONS.items() if score is not None}
    best_kaggle = min(kaggle, key=kaggle.get)
    test_mean = summary["rmse_test"].str.split(" ").str[0].astype(float)
    best_cv = summary["commit"].iloc[test_mean.argmin()]

    def name(c):
        marks = ("⭐ " if c == CHOSEN else "") + ("🏆 " if c == best_kaggle else "") \
            + ("✅ " if c == FINAL else "") + ("📉 " if c == best_cv else "")
        return marks + VERSIONS.get(c, ("?", None))[0]

    table = pd.DataFrame({
        "Versió": summary["commit"].map(name),
        "Commit": summary["commit"].map(lambda c: f"[`{c}`]({c}.md)"),
        "Kaggle públic": summary["commit"].map(
            lambda c: f"{kaggle[c]:.2f}" if c in kaggle else "–"),
        "RMSE test (CV)": summary["rmse_test"],
        "RMSE train": summary["rmse_train"],
        "RMSE test min – max": [f"{a:.2f} – {b:.2f}" for a, b in
                                zip(summary["rmse_test_min"], summary["rmse_test_max"])],
        "Predicció test min / mitjana / max": [
            f"{a:.0f} / {m:.0f} / {b:.0f}" for a, m, b in
            zip(summary["pred_test_min"], summary["pred_test_mitjana"], summary["pred_test_max"])],
    })
    (STATS_DIR / "summary.md").write_text("\n".join([
        "# Comparació de versions del model (€)",
        "",
        f"- ⭐ **Model triat:** {VERSIONS[CHOSEN][0]} (`{CHOSEN}`), "
        f"detall a [{CHOSEN}.md]({CHOSEN}.md)",
        f"- 🏆 **Millor Kaggle públic:** {VERSIONS[best_kaggle][0]} (`{best_kaggle}`), "
        f"{kaggle[best_kaggle]:.2f} €",
        f"- ✅ **Model final (actual):** {VERSIONS[FINAL][0]} (`{FINAL}`), "
        f"Kaggle {kaggle[FINAL]:.2f} €",
        f"- 📉 **Millor RMSE test al CV:** {VERSIONS.get(best_cv, ('?',))[0]} (`{best_cv}`), "
        f"{test_mean.min():.2f} €",
        "",
        to_markdown(table, index=False),
        "",
        "## Com llegir-ho",
        "",
        "- Les versions van en ordre cronològic; cada una afegeix una millora a l'anterior.",
        "- **RMSE test (CV)**: error en euros als viatges que el model no ha vist "
        "(fold de validació). Mitjana ± sd sobre els 15 ajustos (5 folds × 3 repeticions). "
        "Més baix és millor.",
        "- **RMSE train**: error als mateixos viatges amb què s'ha entrenat. "
        "La diferència amb el test mesura el sobreajust (en un KNN cada viatge és el seu propi veí).",
        "- **Kaggle públic**: puntuació real al leaderboard. No l'hem fet servir per triar res (regla 11).",
        "- **Predicció test**: rang i mitjana de les prediccions al `test.csv` de Kaggle. "
        f"La Y real del train va de 14 a 6058 €, mitjana 509 €.",
        "- Clica el commit per veure totes les estadístiques (min, Q1, mediana, mitjana, Q3, max, sd).",
        "- Model 1 (KNN del notebook R) no és aquí perquè no és Python: Kaggle públic 281.75 €.",
        "",
        "Generat amb `uv run autoresearch/stats.py --commit <hash>` "
        "(`--summary` només torna a escriure aquest fitxer).",
        "",
    ]), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", help="score train.py as of this git commit")
    ap.add_argument("--summary", action="store_true", help="only rewrite summary.md")
    args = ap.parse_args()
    if args.summary:
        render_summary(pd.read_csv(STATS_DIR / "summary.csv", dtype={"commit": str}))
        return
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
        f"# {VERSIONS.get(commit, ('Model',))[0]} (`{commit}`): estadístiques",
        "",
        "Comparació amb les altres versions: [summary.md](summary.md).",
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
