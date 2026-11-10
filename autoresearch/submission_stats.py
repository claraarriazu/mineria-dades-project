"""Output statistics of every past model version, read from its submission CSV.

Instant: nothing is retrained. It only describes the Kaggle-test predictions
already saved in submissions/ and compares them with the real train target.
For train/test RMSE per fold, use stats.py (it has to redo the CV).

Usage (from the repo root):
    uv run autoresearch/submission_stats.py   # writes autoresearch/stats/submissions.md
"""

import pandas as pd

import prepare
from stats import FINAL, STATS_DIR, VERSIONS, describe, to_markdown

# file -> (commit, dev CV RMSE, public LB RMSE), copied from NOTES.md -> Kaggle submissions.
LOG = {
    "20261029_knn_k6_cv282.csv": ("–", "282", "–"),
    "20261029_knn_vdm_bag3_cv192.csv": ("4dbec06", "192.34", "206.47"),
    "20261029_knn_vdm_kernel_cv189.csv": ("0f0931d", "189.34", "195.42"),
    "20261030_knn_vdm_nightband_bag6_cv187.csv": ("1b83f98", "186.78", "194.96"),
    "20261030_knn_vdm_resid_bag9_cv185.csv": ("ac8af8f", "184.64", "188.04"),
    "20261030_knn_boost2_k20_bag9_cv183.csv": ("a251c06", "182.65", "192.17"),
    "20261030_knn_boost2_k20_bag9_final_cv182.csv": ("9f9fc11", "182.46", "190.61"),
}


def main():
    _, y = prepare.load_train()
    rows = [{"versió": "**Y real (train.csv)**", "fitxer": "", "CV": "", "Kaggle": "",
             **describe(y)}]
    best = min((v for v in LOG.values() if v[2] != "–"), key=lambda v: float(v[2]))[0]
    # Chronological order (LOG order), then any file not in the log.
    files = sorted((prepare.ROOT / "submissions").glob("*.csv"),
                   key=lambda f: list(LOG).index(f.name) if f.name in LOG else len(LOG))
    for path in files:
        commit, cv, public = LOG.get(path.name, ("?", "?", "?"))
        p = pd.read_csv(path)[prepare.TARGET]
        name = VERSIONS.get(commit, ("KNN k = 6 (no enviat)" if commit == "–" else "?",))[0]
        marks = ("🏆 " if commit == best else "") + ("✅ " if commit == FINAL else "")
        rows.append({"versió": f"{marks}{name} (`{commit}`)", "fitxer": path.name, "CV": cv,
                     "Kaggle": public, **describe(p)})
    table = to_markdown(pd.DataFrame(rows), index=False)

    STATS_DIR.mkdir(exist_ok=True)
    (STATS_DIR / "submissions.md").write_text("\n".join([
        "# Estadístiques de l'output de cada versió (test de Kaggle, €)",
        "",
        "Generat amb `uv run autoresearch/submission_stats.py`, a partir dels CSV de `submissions/`",
        "(prediccions de les 1509 files de `test.csv`). La primera fila és la Y real de `train.csv`.",
        "CV = RMSE de validació creuada; Kaggle = RMSE públic. 🏆 millor Kaggle, ✅ model final.",
        "Comparació de RMSE train/test de cada versió: [summary.md](summary.md).",
        "",
        table,
        "",
    ]), encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
