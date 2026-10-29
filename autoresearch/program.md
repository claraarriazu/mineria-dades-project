# autoresearch: KNN for GASTOFI_TOTAL

An autonomous experiment loop in the style of karpathy/autoresearch: you edit
one file, run a fixed evaluation, keep what improves the score and revert what
doesn't, and repeat. The goal is the **lowest `val_rmse`** (RMSE in euros,
repeated grouped 5-fold CV) with a model that is still **KNN-based** and that
the students can explain.

Read `AGENTS.md` first. Its competition rules are hard constraints.

## Files
| File | Role | You may edit? |
|---|---|---|
| `autoresearch/prepare.py` | Data loading, grouped folds, lockbox, metric | **No, never** |
| `autoresearch/train.py` | Features + KNN model (`fit_predict`) | **Yes, only this** |
| `autoresearch/program.md` | These instructions | No |
| `autoresearch/NOTES.md` | Your research journal (tracked in git) | Yes |
| `autoresearch/results.tsv` | Log of every run (git-ignored) | Append only |

Background worth reading once: `notebooks/02_modelo_knn.Rmd` (the original R
KNN and its findings), `docs/data-notes.md`, `docs/kNN-Completo.R` and
`docs/MEMDA-Clase 7-KNN.pdf` (course material: what the teacher expects KNN to look like).

## Setup (once per session)
1. Work from the repo root `~/mineria-dades-project` on branch `autoresearch/knn`
   (check with `git branch --show-current`). **Never push** and never switch to `main`.
2. Check that `data/raw/train.csv` exists. If not, stop and ask the user to download it.
3. If `autoresearch/results.tsv` doesn't exist, create it with the header
   `commit	val_rmse	val_rmse_std	status	description` (tab-separated).
4. If `results.tsv` has no rows yet, run the unchanged baseline first and log it
   as `keep` with the description `baseline`.

## The experiment loop
LOOP FOREVER:
1. Look at `results.tsv` and `NOTES.md`, and pick one idea. Make **one focused change** to `train.py`.
2. `git commit -am "<short description>"`
3. Run: `timeout 600 uv run autoresearch/train.py > autoresearch/run.log 2>&1`
4. Read the result: `grep -E "^val_rmse|^seconds" autoresearch/run.log`.
   If nothing prints, the run crashed: `tail -n 40 autoresearch/run.log`. Fix
   simple bugs and rerun. If the idea itself is broken, log it as `crash` and revert.
5. Append a row to `results.tsv`: short commit hash, `val_rmse`, `val_rmse_std`,
   status (`keep` / `discard` / `crash`) and a one-line description.
6. **Keep** if `val_rmse` beat the best kept run by **at least 0.5 €**. Also keep an
   equal score with simpler code. Otherwise **discard**:
   `git reset --hard HEAD~1`. (results.tsv is untracked, so it survives the reset.)
7. Every ~5 runs, add to `NOTES.md` what you tried, what worked and **why you
   think it worked**. The students have to defend this orally.

**Never stop to ask the user** whether to continue. They may be asleep. Keep
looping until you are interrupted. If you run out of ideas, re-read the course
PDFs and the notebook, combine near-misses, or try more radical changes.

## Hard rules
- **Only `train.py` changes.** Don't touch `prepare.py`, the folds, the seed or the metric.
- **Never** call `--lockbox` or `--submit`. Those are for the human at the end.
  Never submit anything to Kaggle.
- **KNN-based means** the prediction comes from the targets of the nearest training
  trips. Allowed: any features, encodings, distances, feature weights (learned or
  hand-made), neighbour weighting, target transforms, ensembles of several KNNs,
  and local models fitted on the neighbours. Not allowed: a non-KNN model (trees,
  boosting, global linear regression) as the predictor or in an
  ensemble. Using another model **only to learn distance weights** is fine; say so in NOTES.md.
- **No leakage.** Fit everything (imputers, scalers, encoders, target encodings,
  learned weights) inside `fit_predict`, on `X_train` / `y_train` only.
- **Don't exploit duplicate rows.** Some test rows are exact copies of train rows,
  which is a possible leak (see `docs/data-notes.md`). Don't add any special case
  such as "if distance is 0, copy the target". If you notice something like that,
  write it in NOTES.md and flag it to the user.
- No new packages (never `pip install` or `uv add`). Available: `torch` (CUDA), `numpy`, `pandas`, `scikit-learn`. Run Python only via `uv run`.
- A run should finish in under 10 minutes. The baseline takes seconds.
- Keep the code explainable. A 0.5 € gain bought with 80 lines of opaque code
  isn't worth it. Clever-but-simple is.

## Saving context (so the session lasts)
The loop is long, and every token in your context is gone for good. Keep it lean:
- Never `cat` whole files or logs. Read run results only with the `grep` in step 4,
  and crashes with `tail -n 40`.
- Never print data, DataFrames or the distance matrices.
- Read `train.py` again only when you need to change a part you haven't seen recently.

**Hand big or messy work to Codex** with the `codex:codex-rescue` subagent (Agent
tool, `subagent_type: "codex:codex-rescue"`). Its file reads and test runs stay out
of your context, and you get back only a short summary. Use it for:
- implementing a large idea (more than ~30 lines), such as the learned NCA-style
  metric or local linear regression;
- a crash you can't fix in one or two tries;
- a second opinion when you're stuck, e.g. "the last 10 ideas all failed; here is
  results.tsv; propose 5 new directions".

Every Codex prompt must say: edit only `autoresearch/train.py`; follow
`autoresearch/program.md` (KNN-based, no leakage, no new packages, no `--lockbox`
or `--submit`); run `timeout 600 uv run autoresearch/train.py > autoresearch/run.log 2>&1`
and report the `val_rmse` line; **don't commit, reset or push**. You make the git
commit / keep / discard decision yourself, then log to `results.tsv` as usual.
Do simple one-line changes (k, a flag, dropping a column) yourself, because a Codex
round trip costs more than the edit.

## Ideas to start from (roughly highest value first)
- **Target:** `log1p` target (then `expm1`). The mean of logs is biased low on the
  euro scale, so try the median, a smearing correction, or averaging in euros
  with neighbours chosen in log space.
- **Spend per night:** predict `GASTOFI_TOTAL / NPERNOC` (or per traveller) with KNN,
  then multiply back. Duration is the strongest single predictor (corr ≈ 0.44).
- **k and neighbour weights:** sweep k, and try inverse-distance or Gaussian-kernel weighting.
- **Feature selection:** the R notebook found that a subset (trip type, destination,
  transport, accommodation, motive, `GASTO_*` flags, plus a few numerics) beats
  using all columns. Try backward elimination by groups.
- **Encoding:** map ordinals (`INGR_HOG`, `TAMAMU`, `URBA`, `NIVELEST`, `ANT_*`,
  `NESTR_PPAL`) to numbers. Standardizing one-hot columns overweights rare levels,
  so try leaving dummies unscaled or scaling by group. Collapse rare levels.
- **Engineered features:** `log1p(NPERNOC)`, the number of `GASTO_*` = Sí flags, the
  number of activities, the number of companions.
- **Learned metric (use the GPU):** learn one weight per feature by gradient descent
  on a soft-neighbour loss (NCA-style, leave-one-out inside the training fold), then
  run plain KNN with those weights. This is where the GPU pays off.
- **Local models:** distance-weighted local linear regression on the k neighbours,
  e.g. against `NPERNOC`.
- **Ensembles of KNNs** with different feature sets, k or targets.
