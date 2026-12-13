# Travel-spending model

> **10:00 CET Handoff & Iteration Loop:** Start with [docs/HANDOFF_WORKFLOW.md](../docs/HANDOFF_WORKFLOW.md) for the Dec 13 current state (`4/5` daily submissions left), the 5-stage iteration loop, exact `uv run` reproduction commands, verified invariants, and kill list.

## Latest Update (2026-12-13): `v26` Strictly-Nested Champions & Single-Model Records

1. **`v26_grand` (9 models: `5 src/` + `4 leg`, `tailcal=OFF`, `100%` full-train multi-seed):**
   - Strictly group-nested 4-repeat CV: **`148.28 ± 12.54`** | OOS `r100 = 147.59` | `maxF = 169.68` | Pooled OOF `146.97` (**`17/20` fold wins** vs `v24_grand_pool` `150.01`) | `89-col` nested `148.44` | Public LB `181.78162` (ref `59788519`).
   - Recipe: [experiments/recipes/v26_grand.json](../experiments/recipes/v26_grand.json) + `v26_leg` in [submit_v2.py](submit_v2.py) blended via [src/blend_grand.py](../src/blend_grand.py).
2. **`v26_src_pure` (100% clean `src/`, 7 models, zero legacy, `tailcal=OFF`, `100%` full-train multi-seed):**
   - Strictly group-nested 4-repeat CV: **`148.72 ± 12.46`** | OOS `r100 = 148.28` | `maxF = 171.31` | Pooled OOF `147.39` (**`12/20` fold wins**, `lux = 589.2`) | `89-col` nested `148.81` (locally generated, `top15_mean = 3417.0`, not yet uploaded).
   - Recipe: [experiments/recipes/v26_src_pure.json](../experiments/recipes/v26_src_pure.json).
3. **New Single-Model 20f CV Records (`src/train.py --stage 4`):**
   - `v26_s4_lgb_resid_gam110`: **`153.87 ± 12.06`** (all-time single-model record, first below `154.0`!)
   - `v26_s4_cat_d3_hte_noprior`: **`154.69 ± 13.31`** | `v26_s4_cat_d3_tw135`: **`154.71 ± 12.95`** | `v26_s4_xgb_d5_resid_gam085_gpu`: **`155.20 ± 11.91`** (`-1.61 €` GPU XGB record).

- **Core feature breakthroughs (Waves 19–47):**
  1. **Forensic abroad/business/diaspora features (`forensic_abroad_feats`):** `ABROAD_BIZ_SCORE`, `IS_DIASPORA_OUT_EU` (−512 to −708 € diaspora-VFR gap), `IS_RESTO_MUNDO_LONG`, `OUT_EU_PAQ`, `OUT_EU_HIGH_INGR`, `ABROAD_VIVSEC`.
  2. **Leak-free inner-OOF `OOF_NIGHTLY_V3` linear-prior features + `IS_LUXURY_TRANS`** (`Crucero`/`Embarcación`).
  3. **Tweedie Hessian-compensation weighting (`w = s^2 * (oof_rate/100)^alpha`)** & **2-parameter OOF-verified tail calibration** to undo Tweedie's ~76× downweighting of €3,500+ trips.
  4. **Safe `sqrt(NPERNOC + 5)` extrapolation** (avoiding `log1p` compression on `test.csv`'s `NPERNOC = 174` / `110` stays beyond `train.csv`'s max `93`).

Adversarial validation (`train.csv` vs `test.csv`) confirmed **ROC-AUC = 0.5060** (zero covariate shift), and matched-pair analysis on `train.csv` proved the irreducible noise floor on `long71` is **~€542**. **4 of 5 daily Kaggle submissions remain available** for Dec 12.

## Starting point

The four-member blend at `ab13a71` scores **€155.31 ± 14.25** across 15 development folds. The previous cost-corrected blend at `ef20f1d` scored €156.09 ± 14.44. Another grouped five-fold partition of the same trips gave €155.30 vs €155.62. The public score is 182.77423 for this model and 182.76443 for the earlier distance blend. The experimental lodging-payer duration model scored **180.65515** on the public leaderboard (grouped CV €154.90). See the [long-trip study](stats/20261202-long-trips.md) for paired results, geography ablation and limitations.

[trees.py](trees.py) averages four euro predictions and multiplies by 1.02. XGBoost and two CatBoosts predict spend divided by `sqrt(NPERNOC + 5)`. The [LightGBM member](cost_offset.py) corrects a positive trip-cost estimate fitted by Poisson regression. Five grouped inner folds produce training estimates without seeing the trip's target. The prior pools sparse booking and payer interactions outside Europe while keeping the five original destinations. Two seeded LightGBM corrections share this prior. [submit_blend.py](submit_blend.py) fits all four members on raw training data.

For feature decisions, start with the [submitted model's feature audit](stats/20261202-feature-audit.md), including conditional shuffles, refits and raw encoding checks. The [earlier diagnostics](stats/20261202-diagnostics.md) cover the two preceding models.

## Comparing a candidate

1. State the proposed change and how it should help. Freeze its settings before scoring.
2. Compare both models on the same development rows in [prepare.py](prepare.py). Exact predictor repeats stay together. The standard score is the **mean of 15 fold RMSEs in euros**, across three repeats of five folds. A pooled row-level RMSE answers a different question.
3. Record the mean, fold standard deviation and paired change by repeat. The autoresearch keep threshold is €0.50. Before promoting a new model family, also check whether the gain transfers to another grouped split of development data. The repeats and any new development split reuse trips. The team already evaluated earlier models on the 1,211-row lockbox on December 1. Treat it as spent and keep it outside the search.
4. Log the outcome in [NOTES.md](NOTES.md). Update this page when the incumbent changes. Keep competition test rows out of experiments.

## Earlier results

- On the cost-corrected blend, a shared quadratic log-duration term for package trips raised RMSE in every repeat (€156.09 → €156.79).
- On the distance blend, a sea-crossing flag gave mixed results. A quadratic mean raised RMSE in all three repeats.
- On the preceding blend, changing the duration offset, adding more boosted-tree members, or mixing in a plain Ridge model failed to give a consistent gain. Revisit these only with a new hypothesis.
- [program.md](program.md) and [MODEL_GUANYADOR.md](MODEL_GUANYADOR.md) cover the separate KNN course delivery. [boosting.md](boosting.md) reproduces the earlier tree sweeps. The December 1 analysis reports diagnose earlier model versions. Check their observations against current out-of-fold predictions before using them to choose a change.

For paired experiments, the local archives `data/processed/distance_blend_0dafa2f_seed0_oof.npz`, `data/processed/cost_blend_ef20f1d_seed0_oof.npz` and `data/processed/cost_blend_ab13a71_seed0_oof.npz` each hold the verified 15 validation vectors keyed by `oof_cache.fold_key`. Check the stored model commit and train-file SHA-256 before reuse. This saves refitting the four baseline members for each comparison.
