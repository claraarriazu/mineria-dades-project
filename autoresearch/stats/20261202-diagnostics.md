# Which trips drive the error, and which inputs explain the predictions?

The cost-corrected four-member blend scored **€156.09 ± 14.44** across the 15 standard development folds, down from **€157.12 ± 15.63** for the distance blend. On another grouped five-fold partition of the same development trips, it improved from €157.36 to €155.62. Its biggest improvement was on long trips outside Europe, which still account for almost a quarter of its squared error.

![Held-out feature importance and shares of trips and squared error](20261202-diagnostics.png)

## Where the error occurs

Each of the 4,823 trips has three out-of-fold predictions. For this table, we average each trip's three squared errors before pooling trips. Bias is prediction minus observed spending. A negative value means underprediction. The official development score above averages the 15 fold RMSEs.

| Destination and duration | Trips | Previous RMSE | Current RMSE | Current bias | Current share of squared error |
|---|---:|---:|---:|---:|---:|
| Spain, up to 14 nights | 3,716 | €89.74 | €90.20 | +€5.74 | 25.5% |
| Spain, over 14 nights | 521 | €237.57 | €235.34 | −€4.65 | 24.4% |
| Other Europe, up to 14 nights | 388 | €201.57 | €204.78 | +€7.96 | 13.7% |
| Other Europe, over 14 nights | 49 | €263.67 | €257.32 | +€54.06 | 2.7% |
| Outside Europe, up to 14 nights | 78 | €389.20 | €385.82 | +€40.41 | 9.8% |
| Outside Europe, over 14 nights | 71 | €647.71 | €630.11 | −€63.33 | 23.8% |

The 71 long trips outside Europe are 71 distinct predictor groups. Their median absolute error across repeats is €361. Adding €63.33 to every prediction in that group would improve pooled development RMSE by just €0.19 even with hindsight. A single uplift has little scope to recover the variation among those trips.

Within that group, the 14 package trips have €885 RMSE, €152 mean underprediction and 9.3% of all squared error. The 55 trips explicitly recorded as having no package have €488 RMSE and €34 mean underprediction. These small counts favor sharing information across destinations. A separate model for 14 trips would be hard to validate.

## Which predictors the fitted models use

The [complete ranking](20261202-feature-relevance.csv) covers all 92 raw predictors, three engineered features and seven overlapping blocks. It gives the increase in euro RMSE after shuffling each input on held-out trips. Larger values mean a stronger dependence of predictions on that input. Each entry averages three permutations in each of three held-out folds, covering 2,904 distinct rows. The plot's whiskers show the range of the three fold means. The CSV includes both models, domestic trips and long trips outside Europe.

| Shuffled input | Previous blend | Current blend | Current fold range |
|---|---:|---:|---:|
| Nights (`NPERNOC`) | +€278.70 | +€287.44 | +€257.46 to +€309.73 |
| Accommodation type (`ALOJAPRIN`) | +€101.36 | +€83.31 | +€77.15 to +€93.55 |
| Destination world region (`PAISDEST`) | +€75.29 | +€75.45 | +€45.29 to +€91.46 |
| Destination province (`PROVDEST`) | +€43.01 | +€39.68 | +€30.46 to +€48.97 |
| Lodging block | +€227.48 | +€225.89 | +€207.66 to +€239.64 |
| Destination and residence block | +€144.09 | +€142.34 | +€107.99 to +€160.09 |
| Package block | +€27.55 | +€39.67 | +€19.69 to +€55.40 |

Changing a raw input also rebuilds its derived features, including the duration multiplier and trip-cost estimate. For block tests, all columns in the block move together. Engineered-only tests shuffle the named booster input while preserving its raw inputs and the cost estimate. Shuffling can create unlikely trips, especially when moving a domestic location field onto an international trip. The values measure model reliance under that intervention. They cannot establish causality or the RMSE change achievable by adding or removing a variable and retraining.

## Decisions

- Keep the cost-corrected blend as the local model. It improved ten of the 15 standard folds and four of five folds in the fresh partition. The 95% grouped bootstrap interval for the pooled change spans −€3.36 to +€1.11, so the size of the gain on new trips remains uncertain.
- Keep duration, lodging and geography in the pipeline. Their importance persists across both architectures. A focused follow-up added one shared quadratic term in log duration to the package cost estimate. It worsened all three repeats. Overall RMSE rose from €156.09 to €156.79, and RMSE on the 14 long package trips outside Europe rose from €885 to €928. Keep the existing duration relationship.
- Deprioritize tuning the activity and companion fields. Jointly shuffling them changed RMSE by +€0.84 and +€0.44 respectively, and the sign varied across folds. A retrained block ablation would be needed to justify removing them.

## Reproducing the ranking

Run the following command from the repo root. It refits the four members on development data and writes one row per input, fold and shuffle. Add `--distance-baseline` for the preceding model. Average `delta_rmse` within each fold and then across folds to reproduce the ranking. The lockbox was previously used for another evaluation and stayed outside this analysis.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 uv run --locked --extra xgboost \
  --with lightgbm --with catboost autoresearch/feature_relevance.py /tmp/travel-importance.csv
```
