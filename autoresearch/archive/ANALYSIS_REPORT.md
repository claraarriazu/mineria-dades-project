# Autoresearch Diagnostic Report: Bottlenecks, Feature Tuning & Next Directions

**Date:** 2026-12-01  
**Scope:** Read-only audit of `autoresearch/` (`train.py`, `trees.py`, `xgb.py`, `cat.py`, `oof_cache.py`, `submit_blend.py`, `prepare.py`, `NOTES.md`, `trees-results.tsv`), `notebooks/01_eda_limpieza.Rmd`, `submissions/20261201_trees_xgb_cat_knn_cv163.csv`, and targeted repeat-0 / 15-fold OOF diagnostics on the 4,823 grouped dev rows.  
*(Note: concurrent edits to `xgb.py` and `cat.py` introducing `N_BAG = 3` were observed in the working tree during diagnostics and are noted where relevant.)*

---

## 1. Executive Summary

The tree ensemble in [trees.py](../trees.py) (`162.60` 3-seed mean in `trees-results.tsv`) is a major step up from standalone KNN (`182.46`), **but it is currently leaving several euros of RMSE on the table—and carrying a serious extrapolation risk on `test.csv`.**

Three verified issues are actively holding the score back:
1. **The linear `(NPERNOC + 10)^1.0` rate multiplier breaks down on long trips**—both in dev (`América` 37–43 nights) and in `test.csv` (which contains unseen `NPERNOC = 83, 110, 174`). Switching to a sublinear scaling `(n + 5)^0.65` immediately cut standalone `HGB` repeat-0 RMSE by **`-3.50 €`** (`180.69 → 177.19`), and combining `(n + 5)^0.65` with `Tweedie (p = 1.7)` cut standalone `XGB` repeat-0 RMSE by **`-1.75 €`** (`172.15 → 170.40`).
2. **The equal `1/5` blend gives 20% weight to a `200.40` RMSE Random Forest** trained on raw euros and ~350 sparse one-hot columns, while all three deviance GBDTs (`hgb`, `xgb`, `cat`) systematically underpredict the mean and lose **`37.8%`** of total squared error on just **`3.1%`** of trips (`América`, `Resto del mundo`, `África`).
3. **Feature engineering has been both under-applied in `trees.py` and tested with the wrong protocol:** `fold_features` passes raw columns untouched, yet bulk-adding unregularized features hurt both `HGB` (`+3.96 €`) and `XGB` (`+1.23 €`) because high-cardinality interactions overfit and redundant columns dilute `colsample=0.6`, while pruning all `ACTI_*` flags together threw away top-15 predictors (`ACTI_CIUDADES`, `ACTI_FAMILIA`) and cost **`+3.94 €`**.

---

## 2. Current State of the Ensemble & Component Audit

### 2.1 Member Performance & Correlation (15 Dev Folds, `prepare.py`)

Measured across the 15 grouped dev folds (`3 repeats × 5 folds`, `n_dev = 4,823`):

| Member | Target & Loss | 15-Fold Mean RMSE | Std | 3-Repeat-Avg OOF RMSE | Mean Pred (Actual `509.55`) |
|---|---|---:|---:|---:|---:|
| `cat` (cached seed 0) | `y/(n+10)`, Tweedie 1.9, `w=(n+10)^2` | **169.12** | 19.33 | **166.25** | 502.01 (`-7.54`) |
| `xgb` *(with working-tree `N_BAG=3`)* | `y/(n+10)`, Gamma, `w=(n+10)^2` | **169.70** *(prev 171.13)* | 17.10 | 167.52 | 498.22 (`-11.33`) |
| `cat_rmse` (cached seed 0) | `y/(n+10)`, RMSE, `w=(n+10)^2` | **172.23** | 18.27 | 169.57 | 509.66 (`+0.11`) |
| `hgb` | `y/(n+10)`, Gamma, `w=(n+10)^2` | **174.76** | 17.31 | 170.50 | 500.85 (`-8.70`) |
| `knn` (cached, `train.py`) | `y/(n+10)`, 2-stage NCA + VDM, 9 bags | **182.46** | 20.54 | 180.41 | 505.85 (`-3.70`) |
| `rf` | Raw euros `y`, one-hot (`dummy_na=True`) | **200.40** | 24.16 | 199.94 | 507.79 (`-1.76`) |
| **Current 5-avg (`trees.py`)** | Equal mean of `hgb, rf, xgb, cat, cat_rmse` | **162.42** *(tsv: 162.60)* | — | **162.07** | 503.71 (`-5.84`) |

**Error correlation matrix (3-repeat-averaged OOF residuals):**

| | `hgb` | `rf` | `xgb` | `cat` | `cat_rmse` | `knn` |
|---|---:|---:|---:|---:|---:|---:|
| `hgb` | 1.000 | 0.704 | **0.953** | 0.891 | 0.874 | 0.846 |
| `rf` | 0.704 | 1.000 | 0.733 | 0.702 | 0.730 | 0.793 |
| `xgb` | **0.953** | 0.733 | 1.000 | 0.910 | 0.892 | 0.867 |
| `cat` | 0.891 | 0.702 | 0.910 | 1.000 | **0.945** | 0.844 |
| `cat_rmse` | 0.874 | 0.730 | 0.892 | **0.945** | 1.000 | 0.863 |
| `knn` | 0.846 | 0.793 | 0.867 | 0.844 | 0.863 | 1.000 |

Key takeaways:
- **Extreme redundancy inside the GBDT pair groups:** `hgb` and `xgb` have **`0.953`** error correlation (both are Gamma on `y/(n+10)` with histogram splits), and `cat` vs `cat_rmse` have **`0.945`** correlation.
- **Why `rf` stayed despite `200.40` RMSE:** Its error correlation with GBDTs is `0.70–0.73`, so adding even a weak `200.40` model slightly reduces ensemble variance (`164.15 → 162.42`). That means replacing `rf` with a *stronger* low-correlation model is high leverage.
- **Repeat-averaging variance effect:** Averaging across the 3 CV repeats cuts `cat` from `169.12` (per-repeat `[168.86, 171.78, 169.61]`) to **`166.25`**, and `hgb` from `174.76` to **`170.50`**. Single-fit GBDTs have substantial split/subsample variance that `N_BAG` or CV-fold bagging directly removes.

---

## 3. What Is Sabotaging a Better Score

### 3.1 The Linear `(NPERNOC + 10)` Multiplier Breaks at Long Stays & Extrapolates in `test.csv`

Both [trees.py](../trees.py), [xgb.py](../xgb.py), and [cat.py](../cat.py) copied KNN's target `y / (NPERNOC + 10)` and multiply predictions back by `(NPERNOC + 10)`.

1. **The empirical rate `y / (NPERNOC + 10)` is strongly non-flat (inverted U-shape) in `train.csv`:**

   | `GASTO_ALOJA` | `NPERNOC` bin | Rows | Mean `y` (€) | Mean `NPERNOC` | Mean `y / (NPERNOC + 10)` |
   |---|---|---:|---:|---:|---:|
   | `No` | `(0, 2]` | 1,282 | 99.02 | 1.68 | 8.42 |
   | `No` | `(2, 5]` | 698 | 233.84 | 3.74 | 16.84 |
   | `No` | `(5, 10]` | 652 | 470.82 | 7.51 | **26.75** |
   | `No` | `(10, 20]` | 453 | 591.46 | 14.85 | 23.92 |
   | `No` | `(20, 35]` | 234 | 727.78 | 26.81 | 20.01 |
   | `No` | `(35, 100]` | 97 | 1,002.86 | 50.89 | **16.92** |
   | `Sí` | `(0, 2]` | 589 | 277.88 | 1.64 | 23.72 |
   | `Sí` | `(2, 5]` | 821 | 559.56 | 3.91 | 40.01 |
   | `Sí` | `(5, 10]` | 800 | 890.06 | 7.32 | 51.12 |
   | `Sí` | `(10, 20]` | 291 | 1,363.67 | 14.25 | **56.26** |
   | `Sí` | `(20, 35]` | 89 | 1,620.51 | 26.19 | 45.46 |
   | `Sí` | `(35, 100]` | 28 | 2,157.34 | 50.54 | **37.32** |

2. **Consequences in Dev OOF:** All three large *over-predictions* in CatBoost's top-15 worst OOF errors are `37–43`-night `América` trips (`err = -1772.9, -1380.6, -1183.4`), including row `1364` predicted at **€6,997.9** (above `train.csv`'s max of `€6,058.1`).
3. **Dangerous extrapolation on `test.csv`:** `train.csv` has `NPERNOC` in `1..93`, whereas `test.csv` has unseen lengths **`51, 83, 110, 174`**.
   - Test row `1152` is `NPERNOC = 174`, `España`, `Vivienda en propiedad`, `GASTO_ALOJA = No`, `Tren`.
   - In `submissions/20261201_trees_xgb_cat_knn_cv163.csv`, row `1152` is predicted **`€2,067.08`** (`€1,873.19` in standalone `XGB gamma (n+10)`), whereas 41–43 night `Vivienda en propiedad / GASTO_ALOJA = No` trips in `train.csv` spend `~€377–€744`. Multiplying by `(174 + 10) = 184` scales a rate trained on ≤93 nights linearly to `184x`.

**Verified fix (Repeat-0 experiments):**

| Model & Target Scaling | Repeat-0 RMSE | Fold Std | Test Row 1152 (`NPERNOC=174`) |
|---|---:|---:|---:|
| `HGB` Gamma on `y / (n+10)^1.0` *(current)* | 180.69 | 15.25 | — |
| `HGB` `log1p(y)` + Duan smearing | 178.69 (`-2.00`) | 18.96 | — |
| `HGB` Gamma on **`y / (n+5)^0.65`** | **177.19 (`-3.50`)** | **13.21** | — |
| `XGB` Gamma on `y / (n+10)^1.0` *(current)* | 172.15 | 15.98 | €1,873.19 |
| `XGB` Gamma on `y / (n+3)^0.55` | 171.98 (`-0.17`) | 15.83 | — |
| `XGB` **`Tweedie p=1.7` on `y / (n+5)^0.65`** | **170.40 (`-1.75`)** | **15.20** | **€1,425.55** |

### 3.2 Gamma Loss (`p=2`) Over-Downweights High-Spend Trips

- Gamma deviance $D(y/s, \hat{r}) = 2(-\log\frac{y/s}{\hat{r}} + \frac{y/s - \hat{r}}{\hat{r}})$ is **scale-invariant** and assumes $\text{Var}(y) \propto \mu^2$. Even with `sample_weight = (n+10)^2`, expensive trips *within the same duration* (e.g., luxury hotel / long-haul flights) get downweighted by $1/\mu^2$ relative to euro RMSE.
- **Error concentration in CatBoost OOF (`cat.npz`):**
  - Top spend decile (`y_dec = 9`, `mean = €1,780.18`): accounts for **`71.3%` of total squared error**, underpredicted by **`+€157.37`** on average.
  - Long-haul destinations (`América` 46 rows, `Resto del mundo` 43 rows, `África` 60 rows) are **`3.1%`** of dev rows yet cause **`37.8%`** of total MSE (`América` alone: `18.4%` of MSE, `RMSE = 729.95`, `bias = +€216.20`), while `España` (`87.8%` of rows) has `RMSE = 122.37`.
- **Why `Tweedie p=1.7` beat `Gamma (p=2)` on XGB (`170.40` vs `172.72` at `(n+5)^0.65`):** Tweedie with $p \in [1.3, 1.8]$ keeps the multiplicative log-link ($\hat{r} = \exp(f(x))$) while shifting gradient weight back toward high-spend trips to better match euro RMSE.
- All three deviance models (`xgb`, `hgb`, `cat`) also show a consistent `~1.5%–2.3%` mean underprediction (`-€7.5` to `-€11.3`).

### 3.3 Random Forest Is Unaligned & Over-Weighted

- In [trees.py](../trees.py), `rf` has **RMSE `200.40`** (repeat-0: `201.78`), yet receives **20% weight** in the 5-member equal average.
- On repeat 0, `RF` on `log1p(y) + Duan smearing` got worse (`217.04, std = 33.21`) due to noisy tree leaf `expm1` amplification, whereas a simple **`Ridge on log1p(y) + spline(log1p(NPERNOC)) + Duan smearing`** already beat `RF` at **`198.50`** with less than half the fold variance (`std = 7.98` vs `18.53`).

### 3.4 Secondary Pipeline Checks (Ruled Out / Verified)

- **Training duplicate removal for trees (`~X_train.duplicated()`):** Unlike KNN (where duplicates fill neighbour slots), deduplicating `X_train` **hurt** `XGB` by **`+2.21 €`** (`172.15 → 174.36`), because survey multiplicity reflects real population frequency shared with `test.csv`. Keep duplicates in tree training.
- **Explicit `"NA"` string vs native `NaN` in HGB:** Identical (`180.69` vs `180.69`); HGB already assigns missing values to a dedicated split bin cleanly.
- **Seed variance masking in `trees.py`:** `TREES_SEED` varies `hgb`, `rf`, and `xgb`, while `CACHED = ["cat", "cat_rmse"]` loads fixed seed-0 caches from `oof_cache.py`. (The concurrent `N_BAG = 3` update to `cat.py` / `xgb.py` is addressing part of this.)

---

## 4. Feature Tuning Diagnosis: Why Past Attempts Failed & What to Do

### 4.1 What Current Tree Models Actually Use

XGBoost gain importances (fold 0, `XGB gamma (n+10)`) show heavy concentration on trip-structure drivers, alongside a long sparse tail:
- **Top drivers:** `GASTO_ALOJA` (`0.2535`), `ALOJAPRIN` (`0.1294`), `TRANSPRIN` (`0.0778`), `GASTO_PAQ` (`0.0487`), `DESTESP` (`0.0449`), `PAQ_ALOJA` (`0.0295`), `ACTI_CIUDADES` (`0.0229`), `TIPOVIAJ` (`0.0226`), `NPERNOC` (`0.0222`), `PAISDEST` (`0.0191`), `PAQUETE` (`0.0190`), `NESTR_PPAL` (`0.0155`), `GASTO_BAREST` (`0.0149`), `ACTI_FAMILIA` (`0.0147`), `LOW_COST` (`0.0138`).
- **Bottom tail:** 25 columns have gain `< 0.0016` (mostly rare `ACTI_*` and `VIAJA_*` flags, `URBA`, `CONV`, `FIDELIDAD_DEST`, `VIVSEC`, `PAGO_ALOJA`); 2 columns had `0.00000` gain (`PPAL_TRANSP_PAQ`, `ACTI_JUEGOS`).

### 4.2 Why Previous Feature Attempts Backfired

| Experiment (Repeat 0) | RMSE | Delta vs Base | Why it happened |
|---|---:|---:|---|
| `HGB` + 15 rich EDA/domain features | **184.65** | **`+3.96 €`** | High-cardinality interaction categories (`PAIS_ALOJA`, `PAIS_TRANS`, `TIPO_PAIS`, 35–70 levels) caused sklearn's categorical bitset splits to overfit rare cells (`std 15.25 → 19.37`). |
| `XGB` + compact domain (no high-card interactions) | **173.38** | **`+1.23 €`** | Adding 12 correlated columns while keeping `colsample_bytree=0.6` reduced how often trees saw `GASTO_ALOJA` / `ALOJAPRIN` / `TRANSPRIN`. |
| `XGB` + ordinal `*_NUM` only | **172.35** | `+0.20 €` | Neutral at fixed `colsample=0.6`; XGB already partitions 4–7 level ordinals natively, though `*_NUM` helps linear/RF models. |
| `XGB` replace 26 `ACTI_*` with `N_ACTI` | **176.09** | **`+3.94 €`** | Destroys high-signal individual activities (`ACTI_CIUDADES` = 2.3% gain, `ACTI_FAMILIA` = 1.5% gain). |

### 4.3 Proper Feature-Tuning Protocol for the New Models

1. **Tune features per model family (not inside the 5-model blend), and re-tune `colsample_bytree` / `max_features` / `min_samples_leaf` with the new features.** Any added feature changes feature-subsampling odds at fixed `0.6`.
2. **Replace raw high-cardinality categoricals & interactions with OOF smoothed / hierarchical target encoding** (fitted strictly inside each training fold):
   - Shrink `PROVDEST` (53 levels) toward `CCAADEST` (20 levels), and shrink `PAISDEST × ALOJAPRIN`, `PAISDEST × TRANSPRIN`, `TIPOVIAJ × PAISDEST` toward their main effects using m-estimate smoothing on the rate target (with `log(n)` or smoothed sample counts).
   - This lets `HGB`, `RF`, and linear models exploit fine interactions without categorical bitset overfitting.
3. **Engineer domain-specific non-linear & regime features directly addressing the worst residuals:**
   - **Accommodation-paying regime:** `ALOJA_MERCADO` (`ALOJAPRIN` not in owned/family/free) and `PAID_NIGHTS = NPERNOC * (GASTO_ALOJA == "Sí")` (captures the ~2.5× rate gap between paid and free lodging).
   - **Bundled package transport:** `GASTO_TRANS == "No"` identifies trips where transport is paid inside a package (`mean €1,476.91` vs `€496.96`); interaction `PAQUETE × PAQ_ALOJA × PAQ_TRANSP` + `N_PAQ_ITEMS`.
   - **Business/work-travel anomalies:** Row `1807` (`y=4491.8, p=1909.4`, `América`, `Desplazamiento al centro de trabajo`, where `PAQUETE` is structurally `NaN`) shows work trips abroad behave completely differently from domestic commutes; add `ABROAD_WORK = (PAISDEST != "España") & TIPOVIAJ.isin(["Trabajo", "Desplazamiento al centro de trabajo"])` and `N_PAGO_EMPRESA`.
   - **Group / household ratio & duration shape:** `LOG_NPERNOC = log1p(NPERNOC)`, `MIEMV_SHARE_MH = MIEMV / MH` (group share of household), `SATISF_NA = GRADO_SATISF.isna()`, and clipped `NPERNOC_CLIP = min(NPERNOC, 60)` for rate-multiplication stability.
4. **Selective pruning (not all-or-nothing):** Keep `ACTI_CIUDADES`, `ACTI_FAMILIA`, `ACTI_AREASNATU`, `ACTI_COMPRAS`, `ACTI_NAVEGA`, `ACTI_GASTRO`, `ACTI_VISITASCULTU` and test dropping/collapsing only the bottom ~15 ultra-sparse `ACTI_*` / demographic columns (`gain < 0.0015`) alongside raising `colsample_bytree` (`0.7–0.9`).

---

## 5. Recommended Strategic Roadmap

Ordered by expected RMSE gain per unit of effort (all compliant with [competition rules](../../docs/competition.md#rules) and [AGENTS.md](../../AGENTS.md)):

1. **Fix the Duration Scaling & Loss Function Across All GBDTs (Highest Immediate ROI)**
   - Sweep `(NPERNOC + c)^p` ($c \in \{2, 5, 8, 10\}, p \in \{0.5, 0.65, 0.75, 0.85, 1.0\}$) and cap/smooth the back-multiplier for `NPERNOC > 60` (or predict with a smooth duration baseline `init_score` from Ridge/Spline on `log1p(y)`).
   - Move `XGBoost` (`reg:tweedie`, sweep `p` in `1.4–1.8`) and `CatBoost` (`Tweedie`, sweep `p` in `1.4–1.9`) off pure Gamma (`p=2.0`) and evaluate `log1p(y)` + fold-fitted Duan/power smearing as an additional diverse loss member.
2. **Add Truly Diverse Model Families (Rule 8 Compliant) & Upgrade/Replace `rf`**
   - **LightGBM:** Leaf-wise GBDT (`objective="tweedie"` / `"regression"`), plus `linear_tree=True` (linear models in leaves handle `NPERNOC` slopes naturally without linear rate-multiplier assumptions).
   - **Fix or replace `rf`:** Either train `RF` / `ExtraTrees` on `(y / (n+5)^0.65)` with **OOF target-encoded + ordinal features** (instead of 350 sparse one-hot dummies), or replace raw-euro RF with `Ridge(log1p(y) + splines + interactions)`.
3. **Feature Tuning Per Family + Co-Tuned Hyperparameters**
   - Run clean ablations per model (`xgb`, `cat`, `lgb`, `hgb`) with OOF hierarchical target encoding (`PROVDEST → CCAADEST`, `PAISDEST × ALOJAPRIN`, `PAISDEST × TRANSPRIN`), `ALOJA_MERCADO`, `PAID_NIGHTS`, `ABROAD_WORK`, and pruning of zero/near-zero `ACTI_*` tail columns.
4. **Principled Ensembling & Variance Control**
   - Bag every stochastic model (`N_BAG >= 3`, including `cat` and `cat_rmse` caches) so CV comparisons aren't corrupted by single-seed noise.
   - Replace the unweighted `1/5` mean with **nested out-of-fold regularized non-negative stacking** (or Ridge with non-negative weights / simplex optimization on repeat-averaged OOF predictions), testing whether re-including `knn` (`~5–10%`) helps once GBDT weights are properly balanced.
   - **Overfitting guard:** Since the 20% lockbox was already opened once ([NOTES.md](../NOTES.md#L181-L191)), rely strictly on **nested OOF** for stacking/calibration, check stability across all 3 CV repeats and 15 folds, and prefer simpler structural improvements (like sublinear duration scaling + Tweedie + LightGBM diversity) over fine-tuning dozens of hyperparameters on the same dev splits.
