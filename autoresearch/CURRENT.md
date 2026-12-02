# Travel-spending model

## Starting point

The four-member blend at `ab13a71` scores **€155.31 ± 14.25** across 15 development folds. The previous cost-corrected blend at `ef20f1d` scored €156.09 ± 14.44. Another grouped five-fold partition of the same trips gave €155.30 vs €155.62. The public score is 182.77423 for this model and 182.76443 for the earlier distance blend. See the [long-trip study](stats/20261202-long-trips.md) for paired results, geography ablation and limitations.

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
