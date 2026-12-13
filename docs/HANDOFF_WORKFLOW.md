# Handoff & Iteration Workflow Guide (2026-12-13)

Operational handoff for continuing the **ETR Travel Spending Prediction Challenge** (`etr-travel-spending-prediction`, deadline **Thu 17 Dec 2026 15:00 CET**).

---

## 1. Current State (as of 2026-12-13 09:00 CET)

### Kaggle Leaderboard & Daily Quota
- **Daily quota (2026-12-13):** **3 of 5 submissions remaining today** (resets `01:00 CET`). Two overnight/early-morning submissions were tested: Sub #1 (`v26_grand_full`, ref `59788519`, Public LB `181.78162`) and Sub #2 (`v26_src_pure_full`, ref `59796781`, **Public LB `178.41583`**, beating `v24_grand` `181.56` by `-3.14 €`!).

> **Repository layout:** Active pipeline, features, CV, and frozen `v26` recipes live in `src/` and `experiments/recipes/v26_*.json`; `autoresearch/` is kept read-only as the historical log and for Rule 13 reproducibility of `autoresearch/submit_v2.py` (`v26_leg`).

### Tonight's Breakthroughs (Course-Aligned, Strictly Group-Nested CV)
The pipeline in `src/` uses trees, linear and spline GLMs, kernels and KNN. Evaluated apples-to-apples under **strictly group-nested 4-repeat 20-fold CV** (`P_tr` stacked over all 4 repeats strictly disjoint from outer validation `va` groups in `src/evaluate_v25.py`):

| Ensemble | Members & Setup | Strictly Nested 20f CV | Unseen `r100` | Max Fold | Pooled OOF | Fold Wins vs `v24_grand_pool` | 89-col (`no-TIPOVIAJ`) | Public LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v24_grand_pool` (baseline) | 13 (`v24_lean6` + `leg7`) | `150.01 ± 13.64` | `149.85` | `174.62` | `148.82` | — | — | `181.55757` (`59775059`)* |
| **`v26_src_pure`** | 7 clean `src/` models, `tailcal=OFF`, `mix-full=1.0` | **`148.72 ± 12.46`** | **`148.28`** | **`171.31`** | **`147.39`** (`-1.429`) | **12 / 20** | **`148.81`** (`r100=148.30`) | **`178.41583`** (`59796781`) |
| **`v26_grand`** | 9 (`5 src` + `4 leg`), `tailcal=OFF`, `mix-full=1.0` | **`148.28 ± 12.54`** | **`147.59`** | **`169.68`** | **`146.97`** (`-1.846`) | **17 / 20** | **`148.44`** (`r100=147.60`) | `181.78162` (`59788519`) |

*\*Note: `59775059` (`v24_grand_45_55`) used fixed r0..2 weights and 5-fold bagging + 2p tailcal (`149.21` reported on r0..2 fit); `v24_grand_pool` above is its honest strictly-nested apples-to-apples counterpart (`150.01`).*

- **Top Single-Model 20f CV Records (`v25` & `v26`, all cached in `artifacts/oof/`):**
  - `v26_s4_lgb_resid_gam110`: **`153.87 ± 12.06`** (`r100 = 153.17`, `long71 = 539.79`) — all-time single-model project record (first single model under `154.0`!).
  - `v25_s4_lgb_resid_gam085`: **`154.06 ± 11.93`** (`r100 = 153.35`, `OutEU = 461.3`).
  - `v25_s4_cat_d3_hessian`: **`154.30 ± 13.54`** (`r100 = 153.38`).
  - `v26_s4_cat_d3_hte_noprior`: **`154.69 ± 13.31`** (`r100 = 153.17`, `ES = 115.0`).
  - `v26_s4_cat_d3_tw135`: **`154.71 ± 12.95`** (`r100 = 153.77`, `l71 = 530.9` in slice report).
  - `v26_s4_xgb_d5_resid_gam085_gpu`: **`155.20 ± 11.91`** (`r100 = 154.40`, `long71 = 545.82`, `-1.61 €` GPU XGBoost record).
  - `v26_s4_lgb_nightly_gam090_disag`: **`156.95 ± 13.69`** (`r100 = 156.74`, `y >= 2k` & `lux = 531.2`).
- **Frozen Recipes & Key Code Upgrades:**
  - [experiments/recipes/v26_grand.json](../experiments/recipes/v26_grand.json) and [experiments/recipes/v26_src_pure.json](../experiments/recipes/v26_src_pure.json).
  - `v26_leg` registered in [autoresearch/submit_v2.py](../autoresearch/submit_v2.py).
  - [src/predict.py](../src/predict.py) upgraded: fixed `native_na_applicable` propagation in `_build_cfg`, added `--seed-mult`, fast `--mix-full 1.0` full-train-only path, and optional `--exact-match-knn` writer.
  - [src/blend_grand.py](../src/blend_grand.py) upgraded with Gate 1–4 health checks (`mean in [508.0, 514.0]`, `p95 >= 1405`, `top15_mean >= 3380`, extreme stays `VIAJE_007041` / `VIAJE_007187`).
  - [docs/data-notes.md](data-notes.md) updated with verified recurring-trip counts (`216/1509` exact + no-`TIPOVIAJ` matches; `695/1509` 17-col respondent fingerprints; `225/1509` `person(17)+trip_core(8)` matches).

### Interpreting CV vs Public LB (`148.28` CV vs `181.78` Public LB)
- **Do NOT panic-tune against Public LB (Rule 11):** Adversarial validation (`train.csv` vs `test.csv`) gives `ROC-AUC = 0.5060`. The Public LB uses 30% (`~452` rows) of `test.csv`, so 3–5 extreme €3,000–€6,000 trips dominate `RMSE` (`10.1%` probability of drawing `>= 179.4` from dev OOF by luck alone).

---

## 2. How We Improve the Model — The 5-Stage Iteration Loop

Never tune in bulk or chase random hyperparameters. Every improvement follows this strict 5-stage loop:

1. **Stage 1 — Residual & Error-Slice EDA**
   - Always inspect residuals on **fixed ground-truth slices** (`y >= 2000`, `España`, `Resto de Europa`, `OutEU`, `long71` = Outside-EU & `NPERNOC >= 14`, `lux` = Cruise/Boat, `GASTO_BIENDUR == Sí`, `NPERNOC >= 60`), residual correlation matrix across models, calibration by prediction bin, and top-15 worst errors.
   - *Pitfall avoided:* never judge tail performance using predicted slices (`p >= 2000`) alone because the row set changes between models.
2. **Stage 2 — Fast 2-Repeat Hypothesis Screen (`r=(0, 100)`)**
   - Formulate one clean, domain-justified hypothesis (encoding fix, physics/domain feature, variance-stabilized weighting, depth/topology change).
   - Run ONLY on `repeats=(0, 100)` (`run_cv_experiment(..., repeats=(0, 100))`, ~30s–5m) and check: (a) standalone `r0/r100` + target slice metrics, and (b) **strictly nested add-one / replacement delta** on the curated pool. Kill immediately if neutral or worse.
3. **Stage 3 — Full 20-Fold Promotion (`src/train.py --stage 4`)**
   - Register only proven screen winners in `src/train.py` (`v21_model_registry`) with full multi-seed (`n_seeds=5` LGBM/XGB, `n_seeds=3` CatBoost) and run all 4 grouped repeats × 5 folds (`r=(0, 1, 2, 100)`, using `make_groups` so exact clones stay in the same fold). Outputs save to `artifacts/oof/<run_id>.npz` and log to `experiments/runs.jsonl`.
4. **Stage 4 — Strictly Group-Nested Ensemble Selection (`src/evaluate_v25.py --v26 --freeze`)**
   - Stack `P_tr` across all 4 repeats using strictly outer-`tr` rows (100% disjoint from validation `va` groups).
   - Run greedy backward pruning over curated strong models (never pass weak `162–166` RMSE models into uniform-L2 simplex optimization, or L2 shrinkage pulls weight toward deadweight).
   - Sweep `reg_l2` and `max_w`, test `tailcal=OFF` vs strongly shrunk `tailcal` (`b_max=0.012`) strictly nested, verify the **89-column (`no-TIPOVIAJ`)** grouped CV check, and freeze recipes into `experiments/recipes/`.
5. **Stage 5 — 100% Full-Train Multi-Seed Prediction & Health Gates**
   - Fit **100% full-train** (`--mix-full 1.0 --seed-mult 2` in `src/predict.py`, `--bag-folds 0 --cat-seeds 5` in `autoresearch/submit_v2.py`) — never use 5-fold bagging at test time.
   - Verify all mandatory health gates (`1509` rows, exact `test.csv` ID order, `mean in [508.0, 514.0]`, `p95 >= 1405`, `top15_mean >= 3380`, `VIAJE_007041` (`N=110`) & `VIAJE_007187` (`N=174`) safely concave).

---

## 3. Quick-Start Commands for the 10:00 CET Session

> **Data setup reminder:** `data/raw/train.csv` and `data/raw/test.csv` are git-ignored under Rule 8 (no redistribution). Download them from Kaggle into `data/raw/` before running.

```bash
# 1. Sync environment
git pull
uv sync

# 2. Check Kaggle submission history & remaining daily quota
uv run --with kaggle kaggle competitions submissions -c etr-travel-spending-prediction | head -n 10

# 3. Reproduce strictly group-nested 20f CV evaluation & slice breakdown (after 20f OOFs exist)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python -m src.evaluate_v25 --v26

# 4. Train specific stage-4 20-fold models from data/raw/ (always use this env prefix!)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python -m src.train --stage 4 --models v26_lgb_resid_gam110 v26_cat_d3_hte_noprior

# 5. Reproduce v26_src_pure 100% full-train multi-seed submission from data/raw/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python -m src.predict --recipe experiments/recipes/v26_src_pure.json \
  --output submissions/20261213_v26_src_pure_full_cv14872.csv --mix-full 1.0 --seed-mult 2 --exact-match-knn

# 6. Reproduce v26_grand 100% full-train multi-seed submission from data/raw/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python -m src.predict --recipe experiments/recipes/v26_grand.json \
  --output submissions/20261213_v26_grand_src_part_full.csv --mix-full 1.0 --seed-mult 2

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python autoresearch/submit_v2.py v26_leg 20261213_v26_leg_full --bag-folds 0 --cat-seeds 5

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra xgboost --with lightgbm --with catboost \
  python -m src.blend_grand \
  --src-csv submissions/20261213_v26_grand_src_part_full.csv \
  --leg-csv submissions/20261213_v26_leg_full.csv \
  --w-src 0.558666 --w-leg 0.441334 \
  --output submissions/20261213_v26_grand_full_cv14828.csv --exact-match-knn
```

---

## 4. Verified Invariants & Explicit Kill List (Do Not Repeat)

### Must Preserve
- **Model families:** Keep 100% course-aligned models (trees, Ridge/Poisson/Spline GLMs, kernel/KNN).
- **Decoupled prior stacking (`src/features.py`):** `OOF_NIGHTLY_RATE/LOG` (`p_tree_tr`) stays smooth (`alpha=25, concave, abroad_lux=False, v25_physics=False`), `PayerPoissonPrior` stays `include_v25_physics=False`, while `CleanNightlyRidgePrior` uses `include_v25_physics=True` (`"prior_v25"`) solely as a baseline offset without bloating tree split columns.
- **Data cleaning & missingness (`src/data_prep.py`, `src/priors.py`):** Keep `native_na_applicable=True` for LightGBM/XGBoost (separating `"No informado"` high-spend rows from structural `NaN`), `TAMAMU` trailing whitespace fix, `lodging_regime_v3` luxury vessels, `PAISNACIO` dual-citizenship distinction, and LightGBM `min_data_per_group=100, max_cat_to_onehot=4`.
- **100% full-train fits for submissions (`--mix-full 1.0`, `--bag-folds 0`).**

### Explicit Kill List (Falsified — Do Not Re-Run)
- `log1p(NPERNOC)` scaling (compresses `test.csv`'s `N=174` stay by `-232 €`; keep concave `sqrt(N+5)` or `pow25`).
- 5-fold bagging for test predictions (shrinks `p99` by `-29` to `-87 €` and hurt Public LB).
- Passing weak `162–166` RMSE models (`et_pow25`, `rf_pow25`, `svr_resid`, `multikernel_nightly`, `xgb_pure_tw17`) into uniform-L2 simplex optimization.
- Bulk tree feature blocks / `hte_v25` / `knn_peer` as tree split columns (`+1.5` to `+3.5 €` worse).
- Unconstrained `tailcal` (`b_max=0.045`) and 2-regime Spain/Abroad simplex (`149.11 -> 149.46 -> 149.92` strictly nested).
- `SumOfExp-7comp` (`214.49`), `duration_mode="adaptive"` (`167–176`), `XGBoost payer_ratio` (`171.65`), `CatBoost payer_ratio` (`164.35`), inductive `person_portfolio` prior (`+0.012 €`).

---

## 5. Recommended Next Steps at 10:00 CET

1. **Build directly on `v26_src_pure` (`178.41583` Public LB, `148.72` CV):** Now proven both on strictly nested CV (`148.72`, `lux = 589.2`) AND on the Public LB (`178.41583`, `-3.14 €` ahead of `v24_grand` — drop the legacy `leg:` blend weight drag!).
2. **Break the `0.985` Ridge-residual correlation cluster:** Build genuinely orthogonal non-`CleanNightly` residual baselines (e.g., Tweedie GLM or Spline-Huber GLM baseline + LGBM/CatBoost residual on top) — currently all `resid_wls` models share ~0.99 residual correlation because they subtract the same `CleanNightly + Payer` offset.
3. **Target high-spend residual interaction EDA (`y >= 2000`):** Focus specifically on `GASTO_BIENDUR == Sí` (`bien = 542–589`), `Vivienda completa`, and missing `GRADO_SATISF` on high-income trips.
4. **Update `.Rmd` course deliverables (`notebooks/`):** Port the verified EDA/encoding fixes (`TAMAMU` whitespace, `lodging_regime_v3` luxury vessels, `"No informado"` vs structural missingness, grouped CV with 89-col `no-TIPOVIAJ` check) into the Spanish `.Rmd` course reports.
5. **Hard rules:** Never search/link INE microdata (Rule 6), never tune hyperparameters against Public LB (Rule 11), never commit `data/` or `submissions/`.
