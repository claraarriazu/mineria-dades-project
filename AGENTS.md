# AGENTS.md

Context and instructions for AI coding agents working on this project.

## Project overview
This is a university data-mining course project ("Mineria de dades") for the private Kaggle competition **ETR Travel Spending Prediction Challenge**.

- **Task:** regression. Predict `GASTOFI_TOTAL`, the total spending of a trip in euros. Each row is one trip from a Spanish travel survey (August 2025).
- **Metric:** RMSE on the raw euro scale. Lower is better.
- **Deadline:** Thu 17 Dec 2026, 15:00 Madrid time. Max 5 submissions per day and 2 final selections.
- The grade depends on the **process**, not only the leaderboard: EDA, preprocessing, validation, model comparison, feature engineering, interpretation, code quality and reproducibility.

Read these before doing modelling work:
- [docs/competition.md](docs/competition.md): the full competition text from Kaggle (overview, evaluation, column descriptions, rules, timeline and open questions).
- [docs/data-notes.md](docs/data-notes.md): verified facts about the CSVs (shapes, missingness, quirks).

## Repository structure
```
AGENTS.md            # this file (CLAUDE.md just imports it)
README.md
docs/
  competition.md     # Kaggle competition text + rules
  data-notes.md      # verified data facts
data/
  raw/               # train.csv, test.csv as downloaded from Kaggle (never modify)
  processed/         # derived datasets written by our code
notebooks/
  01_eda_limpieza.Rmd  # 1st delivery: EDA, cleaning, new variables (R) -> data/processed/*_clean.{csv,rds}
  02_modelo_knn.Rmd    # KNN model delivery (R)
autoresearch/        # current spending model: start with autoresearch/CURRENT.md; KNN-only loop: autoresearch/program.md
pyproject.toml       # Python dependencies, managed with uv (uv.lock pins versions)
submissions/         # generated submission CSVs
```
`data/raw/`, `data/processed/` and `submissions/` are tracked in git with an empty `.gitkeep` only. Their **contents are git-ignored** because of the competition's no-redistribution rule. Everyone must use these exact paths, and code must load data from `data/raw/train.csv` and `data/raw/test.csv` using paths relative to the repo root.

Planned, to be created as needed: `src/` for reusable pipeline code.

## Setup
- **Data:** each team member downloads `train.csv` and `test.csv` from the Kaggle competition's Data tab and puts them in `data/raw/`. Keep the file names unchanged.
- If `data/raw/train.csv` is missing, tell the user to download it. Don't look for the data anywhere else.
- Python is managed with **uv**, never pip. `uv sync` creates `.venv` from `pyproject.toml` / `uv.lock`, `uv run <script>` runs code in it, and `uv add <pkg>` adds a dependency. PyTorch comes from the CUDA 12.8 index, so it uses the GPU (an RTX 3060 on the WSL machine).
- Python 3.14 on Windows. Currently installed: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.
- R 4.2 (`C:/Program Files/R/R-4.2.1`) with `rmarkdown` and `knitr` for the `.Rmd` deliveries. Knit from RStudio; the notebooks resolve paths to the repo root themselves.
- Add other libraries (e.g. `lightgbm`, `catboost`, `xgboost`, `seaborn`) with `uv add` when you introduce them.
- Read the CSVs with the default UTF-8 encoding. On the Windows console set `PYTHONIOENCODING=utf-8` so accents print correctly.

## Running / workflows
- **Validation:** use K-fold CV on `train.csv` (e.g. 5-fold, shuffled, fixed seed) and report the mean ± std of RMSE in euros. Train and test both come from the same month, so a random split is valid. Don't tune against the public leaderboard (rule 11).
- **Log target:** if you train on `log1p(GASTOFI_TOTAL)`, transform predictions back with `expm1` **before** computing RMSE.
- **Leakage:** fit all preprocessing (imputers, encoders, target encoding, scalers) inside the CV folds, e.g. in an sklearn `Pipeline`.
- **Submission:** write `ID,GASTOFI_TOTAL` with a header, one row per `test.csv` ID in the same order, and numeric predictions only. There's no `sample_submission.csv`, so build it from `test.csv`. Before saving, check that the row count is 1509 and there are no NaNs or negative predictions.
- **Reproducibility (rule 13):** the full pipeline must run end to end from `data/raw/`: load → preprocess → train → predict → write submission. Fix random seeds and don't rely on manual steps.

## Data
- `train.csv`: 6,034 rows × 94 columns, including the target. `test.csv`: 1,509 rows × 93 columns.
- `ID` (`VIAJE_xxxxxx`) is an identifier only. Never use it as a feature.
- `ANYO` and `MES` are constant (2025 / Agosto) and should be dropped.
- Most missing values are **structural** ("not applicable"): package, booking, low-cost/AVE and who-pays fields are 60–97% missing. Prefer an explicit "not applicable" category over mode imputation.
- `GASTO_*` columns are Sí/No flags showing whether money was spent in each category. They are not amounts and are allowed as features.
- `CCAA_RESIDENCIA` is an integer code, so treat it as categorical. Several columns are ordinal (`INGR_HOG`, `TAMAMU`, `URBA`, `NIVELEST`, `ANT_*`, `NESTR_PPAL`).
- The target is heavily right-skewed (mean ≈ 509 €, max ≈ 6058 €).

## Conventions
- Write the code and comments in English. Exception: the `.Rmd` course deliveries are written entirely in Spanish, including code comments. Keep the original Spanish column names and category values unchanged.
- Never modify the files in `data/raw/`. Write derived data to `data/processed/`.
- Name submission files descriptively, e.g. `submissions/YYYYMMDD_<model>_cv<rmse>.csv`, and log each one with its CV score.
- Prefer clear, explainable code over clever code. The students must be able to explain and justify every step (rule 9).

## Notes for agents
- **Competition rules are hard constraints** (see `docs/competition.md` → Rules):
  - Never try to recover the test targets: no searching INE/ETR survey microdata, no record linkage, no exploiting leaks.
  - **If something looks like a leak, stop and tell the user so they can report it to the teaching staff. Don't use it.**
  - External data is OK only to enrich predictors, and only if it is public and free.
  - **Don't redistribute the data:** keep `data/` out of git and never upload it to external services.
- Don't make Kaggle submissions or change anything on Kaggle unless the user explicitly asks. Submissions are rate-limited.
- Explain your modelling decisions. The user has to defend the solution orally, so favour transparent steps and short justifications in notebooks.
- Unresolved questions for the host are listed in `docs/competition.md` → Open questions. Don't assume answers to them.
