# Deep Audit: Over-Tuning, KNN Carry-Over & Generalization Reality in `autoresearch/`

**Date:** 2026-12-01  
**Scope:** Strictly read-only statistical and cross-model audit of `autoresearch/` (`results.tsv`, `boosting-results.tsv`, `forest-boosting-results.tsv`, `xgboost-results*.tsv`, `refine-results.tsv`, `trees-results.tsv`, `NOTES.md`, `train.py`, `trees.py`, `xgb.py`, `cat.py`, `oof_cache.py`), `stats/summary.md`, and `submissions/`. Zero repository code was modified, and the reserved lockbox was **not** touched.

---

## 1. Core Answer: Your Intuition Is Backed by Hard Data

Your concern has two distinct parts—and **both are confirmed empirically**:

1. **Multiple-testing / Winner's Curse on the same 4,823 dev rows:** Across the seven experiment logs, **667 main experiment rows** (plus 9 smoke rows) were evaluated on the exact same 15 dev folds (`3 repeats × 5 grouped folds`). Past the big structural breakthroughs, dozens of small `0.3–0.9 €` keeps sit inside the statistical noise floor—and **paired group-bootstrap tests across the 4,489 independent trip groups** show that once you have `CatBoost + XGBoost`, adding `HGB` (`p = 0.38`) or `KNN` (`p = 0.42`) produces **no statistically significant gain**.
2. **KNN-centric design choices do not transfer to trees—and actively sabotage them:** `trees.py`, `xgb.py`, and `cat.py` inherited KNN's target scaling (`y / (NPERNOC + 10)`), KNN-era feature instincts, and hyperparameters tuned for raw-euro squared error. Across 15-fold controlled tests, **replacing KNN's choices with tree-appropriate ones yields immediate `2–3+ €` gains**, while **KNN's own engineered features (`N_GASTO`, `N_ACTI`, `NOCHES_BANDA`) make HGB `+2.51 €` worse**.

---

## 2. How Much Was Real Signal vs. Multiple-Testing Noise?

### 2.1 Experiment Volume on the Single Dev Split (`n_dev = 4,823`, `4,489` groups)

| Log | Model Family | Rows Logged | Best Score | Median Score | P10 Score |
|---|---|---:|---:|---:|---:|
| `results.tsv` | KNN ([train.py](../train.py)) | 99 *(27 kept)* | 182.46 | 189.23 | 185.51 |
| `boosting-results.tsv` | HGB (raw euros) | 122 | 175.93 | 185.78 | 177.52 |
| `xgboost-results.tsv` | XGB CPU (raw euros) | 65 | 177.83 | 187.39 | 181.75 |
| `xgboost-results-cuda.tsv` | XGB GPU (raw euros) | 65 | 178.77 | 188.09 | 182.29 |
| `forest-boosting-results.tsv` | RF + HGB blends | 176 | 175.37 | 177.83 | 175.57 |
| `refine-results.tsv` | Local sweep around winner | 73 | 175.25 | 175.45 | 175.35 |
| `trees-results.tsv` | Multi-tree + KNN blends | 67 *(16 kept)* | 162.60 | 170.37 | 166.41 |
| **Total** | | **667** *(+9 smoke)* | | | |

Notice the compression in `refine-results.tsv`: 73 evaluations all sit between `175.25` and `175.45` (`0.20 €` spread), while single-seed / fold noise is `±0.5–1.0 €`.

### 2.2 Paired Group-Bootstrap Significance Tests (`3,000` Resamples over `4,489` Independent Groups)

Using 3-repeat-averaged OOF predictions on dev (so clustered duplicate trips are resampled together as whole groups, avoiding inflated significance):

- **Individual 3-repeat-averaged OOF RMSEs** *(vs 15-fold mean RMSE)*:
  - `cat` (`Tweedie 1.9`, cached seed 0): **`166.25`** *(15-fold: `169.12`)*
  - `xgb1` (`Gamma`, 1 seed): **`167.52`** *(15-fold: `169.70`)*
  - `cat_rmse` (`RMSE`, cached seed 0): **`169.57`** *(15-fold: `172.23`)*
  - `hgb` (`Gamma`): **`170.50`** *(15-fold: `174.76`)*
  - `knn` (cached, [train.py](../train.py)): **`180.41`** *(15-fold: `182.46`)*
  - `rf` (raw euros, one-hot): **`199.94`** *(15-fold: `200.40`)*

- **Does adding each model actually improve generalization?**

| Transition (3-repeat OOF) | Observed Delta | 95% Group-Bootstrap CI | One-Sided `p`-value | Verdict |
|---|---:|---:|---:|---|
| `cat` (`166.25`) → `t3 = mean(cat, cat_rmse, xgb1)` (`162.95`) | **`-3.31 €`** | **`[-6.88, -0.40]`** | **`0.0123`** | **Statistically real** |
| `t3` (`162.95`) → `t4 = mean(cat, cat_rmse, xgb1, hgb)` (`162.70`) | `-0.25 €` | `[-1.92, +1.58]` | `0.3803` | Noise (`corr(hgb, xgb) = 0.953`) |
| `t4` → `t4 + 10% knn` | `-0.09 €` | `[-0.99, +0.77]` | `0.4200` | Zero reliable gain |
| `t4` → `t4 + 20% knn` | `+0.26 €` | `[-1.51, +1.94]` | `0.3743` | Slightly worse |
| `t4` → `t4 + 25% knn` | `+0.60 €` | `[-1.60, +2.67]` | `0.2917` | Worse |
| `t4` → `t4 + 35% knn` | `+1.59 €` | `[-1.44, +4.40]` | `0.1517` | Hurts |

**What this proves:**  
1. The **core tree diversity (`CatBoost Tweedie + CatBoost RMSE + XGBoost`)** is genuinely real (`p = 0.0123`).  
2. **`KNN` (`9f9fc11`) is no longer helping the tree ensemble**—even at 10% weight, its effect is `-0.09 €` (`p = 0.42`).\
3. **`HGB` is nearly redundant with `XGB`** (`0.953` residual correlation), adding `-0.25 €` (`p = 0.38`).

### 2.3 Looking Back at KNN's Own 100-Run Trajectory (`results.tsv`)

The KNN trajectory itself illustrates the exact pattern:
- **Runs 1–21 (`369.55 → 192.34`, `-177.21 €`):** Five big structural breakthroughs (`y/(n+1)`, unscaled dummies + `k`, NCA metric learning, VDM, `offset=10`, temperature/steps).
- **Runs 22–60 (`192.34 → 186.78`, `-5.56 €` over 38 runs):** Gaussian kernel (`-2.3`), 6 bags (`-0.8`), `NOCHES_BANDA` (`-0.8`), counts (`-0.7`)—and one fake gain (`698d497` random subspace) that later blew up to `219.37` on a different seed and had to be reverted.
- **Runs 61–100 (`186.78 → 182.46`, `-4.32 €` over 40 runs):** Stacked seven tiny `0.5–0.9 €` tweaks (`dedupe + nights weight`, `9 bags`, `stage-2 residual KNN`, `30 nbs`, `stage-2 own metric`, `shrink=1.0`, `k=12→20`). On Public LB, the last three tweaks moved **the wrong way**: `188.04` (`ac8af8f`, dev `184.64`) → `192.17` (`a251c06`, dev `182.65`) → `190.61` (`9f9fc11`, dev `182.46`).

---

## 3. Why KNN-Inherited Choices Are Hurting the Tree Models

Every major assumption below was carried over from KNN (or from raw-euro sweeps) into [trees.py](../trees.py) / [xgb.py](../xgb.py) / [cat.py](../cat.py) without testing whether it fits trees:

### 3.1 `NIGHT_OFFSET = 10.0` (`y / (NPERNOC + 10)^1.0`) — A KNN Crutch That Misfires on Trees

KNN needed `y / (NPERNOC + 10)` so a 2-night query could borrow from 7-night neighbors using one linear multiplier. Trees **do not need** a rigid linear multiplier—and in `train.csv`, `y / (NPERNOC + 10)` is **not constant across duration**:
- `GASTO_ALOJA = No`: `8.42` (1–2n) → `26.75` (6–10n) → `20.01` (21–35n) → **`16.92`** (36+n).
- `GASTO_ALOJA = Sí`: `23.72` (1–2n) → `56.26` (11–20n) → `45.46` (21–35n) → **`37.32`** (36+n).

Because `trees.py`, `xgb.py`, and `cat.py` multiply predictions by `(NPERNOC + 10)^1.0`:
- All three major over-predictions in CatBoost's top-15 dev errors are 37–43 night `América` trips (`err = -1773, -1381, -1183`), up to **€6,997.9** (above train max `€6,058.1`).
- In `test.csv`, `NPERNOC` goes up to **`174`** (unseen values `51, 83, 110, 174` vs train max `93`). Test row `1152` (`174` nights, `España`, `Vivienda en propiedad`, `GASTO_ALOJA=No`, `Tren`) is predicted **`€2,067.08`** in `submissions/20261201_trees_xgb_cat_knn_cv163.csv` (`€1,873.19` in standalone `XGB`), while 41–43 night analogs in train spend `~€377–€744`.

**15-Fold Proof (All 3 Repeats):**

| Model & Duration Scaling | 15-Fold Mean RMSE | Std | 3-Repeat OOF RMSE | Test Row 1152 (`NPERNOC=174`) |
|---|---:|---:|---:|---:|
| `HGB gamma` on `y / (n+10)^1.0` *(current)* | 174.63 | 16.71 | 171.02 | — |
| `HGB gamma` on **`y / (n+5)^0.65`** | **172.48 (`-2.15`)** | 17.11 | **168.90 (`-2.12`)** | — |
| `HGB` on `log1p(y)` + Duan smearing | 177.67 (`+3.04`) | 21.22 | 174.81 (`+3.79`) | — |
| `XGB gamma` on `y / (n+10)^1.0` *(rep0)* | 172.15 | 15.98 | — | €1,873.19 |
| `XGB Tweedie=1.7` on **`y / (n+5)^0.65`** *(rep0)* | **170.40 (`-1.75`)** | **15.20** | — | **€1,425.55** |

*(Warning from our own check: `HGB log1p(y) + smearing` looked `-2.00 €` better on Repeat 0 alone (`178.69` vs `180.69`), then failed on Repeats 1–2 (`177.67` vs `174.63`). Single-repeat checks lie easily!)*

### 3.2 Unnormalized `sample_weight = (NPERNOC + 10)^2` Accidentally Disabled XGBoost Regularization

In [xgb.py](../xgb.py), `min_child_weight = 12` and `reg_lambda = 5.0` were carried over from the unweighted (`w = 1`) squared-error sweep (`xgboost-results-cuda.tsv`). When `sample_weight = (NPERNOC + 10)^2`:
- `w` ranges from **`121`** (`NPERNOC=1`) to **`10,201`** (`NPERNOC=91`), with **mean `387.2`**.
- Under `reg:gamma`, every single row has Hessian $h_i \approx w_i \ge 121 \gg 12$. Thus `min_child_weight = 4`, `12`, and `24` (all tested in `trees-results.tsv`!) were **all effectively zero** (allowing 1-row leaves!), and `reg_lambda = 5.0` was **~387× weaker** than intended.
- **15-Fold Proof:** Normalizing `w` to mean `1.0` at `mcw = 12` made XGB **`+3.54 €` worse (`169.70 → 173.24`)**, and `mcw = 4` got **`171.41` (`+1.71 €` worse)**. Why? Because `mcw = 12` is too restrictive for rare expensive clusters (`América` has only 46 rows in dev!), so unnormalized `w ~ 387` only worked by *accidentally* turning `mcw` off (`~0.03`). Proper `min_child_weight` (`~0.5–2` at `mean(w)=1`) and `reg_lambda` have never actually been tuned on the rate target.

### 3.3 KNN's Features Hurt Trees (`+2.51 €` Worse on 15-Fold HGB)

| Feature Set | Model (15-Fold) | Mean RMSE | 3-Repeat OOF | Delta vs Raw Features |
|---|---|---:|---:|---:|
| Raw features (`trees.py` `fold_features`) | `HGB gamma (n+10)` | 174.63 | 171.02 | baseline |
| **+ KNN features (`N_GASTO`, `N_ACTI`, `NOCHES_BANDA`)** | `HGB gamma (n+10)` | **177.14** | **172.90** | **`+2.51 €` WORSE** |
| Raw features | `XGB gamma (n+10)` *(rep0)* | 172.15 | — | baseline |
| Replace 26 `ACTI_*` with `N_ACTI` | `XGB gamma (n+10)` *(rep0)* | **176.09** | — | **`+3.94 €` WORSE** |
| + 15 EDA/domain features (incl. high-card interactions) | `HGB gamma (n+10)` *(rep0)* | **184.65** | — | **`+3.96 €` WORSE** |
| + Compact domain features (`*_NUM`, `ALOJA_MERCADO`, etc.) | `XGB gamma (n+10)` *(rep0)* | **173.38** | — | **`+1.23 €` WORSE** |

Why?
1. **KNN needed `NOCHES_BANDA` and `N_GASTO`/`N_ACTI`**, whereas trees split `NPERNOC` directly and rely heavily on *specific* flags (`GASTO_ALOJA` = `25.4%` XGB gain, `ACTI_CIUDADES` = `2.3%`, `ACTI_FAMILIA` = `1.5%`).
2. **Dumping extra correlated features at fixed `colsample_bytree = 0.6` / `max_features = 0.6`** dilutes split selection of the dominant cost drivers (`GASTO_ALOJA`, `ALOJAPRIN`, `TRANSPRIN`, `GASTO_PAQ`, `DESTESP`), while raw high-cardinality interaction categories (`PAISDEST × ALOJAPRIN`) overfit sklearn HGB's optimal bitset splits.
3. **Deduplicating `X_train`** (`~X_train.duplicated()`) helped KNN (`-0.65 €`) because duplicates hogged `k = 20` slots, **but hurt XGBoost (`172.15 → 174.36`, `+2.21 €` on rep0)** because duplicate multiplicity reflects real survey frequency shared with `test.csv`.

### 3.4 Sweeps & Ensemble Structure Carried Over Unchecked

- The `506` hyperparameter-sweep runs in `boosting.py`, `forest_boosting.py`, `xgboost-results*.tsv`, and `refine.py` all optimized **squared error on raw euros**. Yet `trees.py` kept HGB's raw-euro winner (`max_leaf_nodes=7`, `lr=0.08`) for Gamma loss, and `xgb.py` started from CUDA's `178.77` raw-euro winner rather than CPU's `177.83` winner (`max_depth=3, lr=0.06, colsample=1.0, mcw=4`).
- `rf` (`200.40` RMSE, raw euros, ~350 sparse one-hot columns) still receives **20% equal weight** in `trees.py` solely because its errors are less correlated (`0.70–0.73`) than the GBDT pairs (`0.89–0.95`).

---

## 4. What Non-Tree / Clean Alternatives Show

To check whether stepping outside the tree + KNN box adds *real* diversity, we tested clean non-tree baselines on Repeat 0 (without rate-target hacks):

| Model (Repeat 0) | Standalone RMSE | Fold Std | Corr vs CatBoost | Effect in Blend |
|---|---:|---:|---:|---|
| `Ridge + Spline(log NPERNOC) + interactions` (`log1p` + smearing) | **199.54** *(no inter: 198.50)* | **7.98** | — | Beats raw-euro `RF` (`201.78`, std `18.53`) with <½ the variance |
| `XGB Tweedie=1.6` + `base_margin = log(Ridge)` | 183.03 | — | — | Needs dedicated depth/lr tuning; fixed rate-target trees still beat it |


---

## 5. Summary Verdict & Principles If You Continue

1. **Yes—over-tuning on the 15 dev folds and carrying KNN assumptions into trees were both holding the project back.** The only indisputably real gains in the post-KNN phase came from **model-family + loss diversity** (`CatBoost Tweedie + CatBoost RMSE + XGBoost`, `p = 0.0123`) and **fixing the rate/loss physics** (`(NPERNOC+5)^0.65` `-2.15 €` on 15-fold HGB; `Tweedie p=1.7` + `(n+5)^0.65` `-1.75 €` on rep-0 XGB).
2. **Raise the keep bar before any future changes:** Because 667 evaluations already ran on dev and the 20% lockbox was already opened once, **sub-1 € tweaks on dev CV are not trustworthy evidence.** Any future change should pass **all 3 CV repeats** AND **paired group-bootstrap `p < 0.05`** (or be evaluated via **nested CV**).
3. **Tune each model family on its own terms (not by KNN's recipe):**
   - Replace `(NPERNOC + 10)^1.0` with sublinear `(NPERNOC + c)^p` (and cap extreme `NPERNOC` extrapolation on `test.csv`), normalize `sample_weight` to mean `1.0`, and re-tune `min_child_weight`/`reg_lambda`/`colsample` for `Tweedie` (`p ∈ [1.4, 1.8]`) rather than Gamma.
   - Replace bulk raw feature dumps with **OOF hierarchical target encoding** (`PROVDEST → CCAADEST`, `PAISDEST × ALOJAPRIN`) and **selective pruning** of dead-weight binary tails while preserving top flags (`ACTI_CIUDADES`, `ACTI_FAMILIA`).
   - Replace raw-euro `RF` (`200.40`) and redundant `HGB` (`corr = 0.953` with XGB) with genuinely distinct model families (**LightGBM** with `linear_tree`/Tweedie or **Ridge+Spline**), combined via **nested OOF weights** rather than an equal `1/5` average.
