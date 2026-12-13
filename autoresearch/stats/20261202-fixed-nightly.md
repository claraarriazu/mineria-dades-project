# Fixed and recurring trip costs

Reference model: lodging payer × duration, public RMSE 180.65515. All comparisons use held-out euro predictions on the 4,823 development trips. The primary score averages 15 grouped fold RMSEs. The subgroup scores pool the squared errors of the same trips across three repeats. Every trial gave the payer model 80% weight and its new component 20%. The weight was fixed before scoring.

| Recurring-cost model | Primary RMSE ± fold SD | Additional partition (repeat 100) | 215 unusual lodging trips | 71 long trips outside Europe |
|---|---:|---:|---:|---:|
| Payer baseline | 154.90 ± 13.90 | 154.30 | 316.36 | 616.54 |
| Linear nights | 155.54 ± 14.22 | 154.71 | 320.23 | 617.44 |
| Square root of nights | 154.87 ± 14.98 | 154.41 | 313.00 | 611.63 |
| Linear when lodging spend is reported, square root otherwise | 156.48 ± 14.88 | 155.64 | 323.29 | 628.94 |
| Square root with tree correction throughout | 154.56 ± 14.59 | 154.40 | 317.76 | 615.08 |
| Square root with selective tree correction | 154.10 ± 14.90 | See repeat 101 below | 313.00 | 611.46 |

## What the models learn

The fixed component uses trip attributes such as destination, transport, booking, payer and approximate domestic distance. The recurring component uses lodging type, lodging spend and package inclusion, payer, destination and trip type. Ridge regression fits their sum to observed euro totals, with the recurring component multiplied by duration relative to five nights. The fixed and recurring amounts are estimates. The survey has no itemized prices to validate them separately.

For the corrected model, a LightGBM regressor predicts the error of the square-root estimate using the survey predictors and estimated cost. Five grouped inner folds supply the training estimates so the correction never learns from an in-sample cost estimate for that trip. The outer validation trips stay outside both fits.

## Why test selective correction?

The simple square-root model helped the 215 cases with non-market main lodging and lodging spend, or market main lodging and no lodging spend. The corrected model gave up that gain. On repeat 100 their lodging RMSEs were €310.75 and €315.39, respectively, versus €314.83 for the payer model. These cases often involve packages or several trip stages. The main lodging answer can describe only part of the trip.

We therefore kept the simple estimate for that group and used the corrected estimate elsewhere. Group membership uses raw survey answers available at prediction time. The rule improved each primary repeat by €0.71, €0.44 and €1.25, winning 10 of the 15 folds. The diagnostic results from the primary repeats and repeat 100 informed the rule, so repeat 101 was reserved for its follow-up check. All partitions reuse the same development trips.

Pooling rows gives RMSE €155.45 for payer and €154.73 for selective correction. A paired bootstrap of distinct predictor groups (2,000 draws, seed 2026), retaining all three held-out squared errors per trip, gave a 95% interval of −€1.78 to +€0.41 for the pooled change. This interval conditions on the fitted predictions and omits the additional uncertainty from choosing the rule.

## Follow-up validation

On repeat 101, payer scored €152.76 ± 15.55 and selective correction €152.58 ± 15.92. Selective correction won three of five folds. The unusual lodging cases improved from €304.91 to €304.08. The 71 long trips outside Europe worsened from €598.04 to €599.81. Keep selective correction as the local candidate on overall validation. The extra partition suggests a smaller gain than the primary repeats, and the long-trip gain did not replicate.

## Reproduction

Run from the repository root with OpenBLAS limited to one thread. Use the same uv prefix for each command.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/fixed_nightly.py
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/fixed_nightly.py --mode corrected
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/fixed_nightly.py --mode selective --repeats 0 1 2 101
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/submit_blend.py 20261202_selective_nightly_cv15410 --cost-variant selective_nightly
```

The final command fits on all training data and writes a local CSV. All 1,509 predictions were finite and nonnegative and their IDs matched competition test order. No leaderboard submission was made.

## Follow-up experiments on the selective model

Eight variants were evaluated before the 01:00 Kaggle submission. All used the same 80/20 ensemble weights and the same grouped development trips. The primary metric is the mean of 15 fold RMSEs. The subgroup columns pool the held-out squared errors. Each row is a separate comparison with the frozen selective model.

| Variant | Primary RMSE ± fold SD | 215 unusual lodging trips | 71 long trips outside Europe |
|---|---:|---:|---:|
| Frozen selective model | 154.10 ± 14.90 | 313.00 | 611.46 |
| Add transport booking lead time by mode, transport spend by mode and transport inclusion in package | 154.28 ± 14.90 | 314.00 | 611.06 |
| Add household income, income by lodging market status and hotel stars by destination region | 153.87 ± 14.99 | 311.60 | 604.30 |
| Add both transport and lodging terms | 153.91 ± 14.87 | 312.57 | 604.53 |
| Average two squared-loss correction seeds | 154.03 ± 14.90 | 313.00 | 610.65 |
| Average squared-loss and Huber corrections | 154.12 ± 15.00 | 313.00 | 611.08 |
| Add destination province, autonomous community and community by lodging market status | 154.17 ± 14.93 | 311.95 | 611.46 |
| Add province terms and income/hotel terms | 153.90 ± 14.84 | 311.21 | 605.32 |
| Add income/hotel terms and also allow income and star rating to change the payer model's duration slope | 154.17 ± 14.98 | 313.95 | 607.83 |

The income/hotel variant had the best primary result and improved all three repeat means. Its €0.23 overall gain fell below the €0.50 keep threshold. The 71-trip gain of €7.16 motivated checking its transfer to another grouped split. The same split also evaluated the transport and combined variants. The other five variants stopped at standard validation.

To reproduce, use the fixed-nightly command above with `--mode travel_cost --repeats 0 1 2 102`. Use `--mode correction`, `--mode geography` and `--mode budget_prior` with `--repeats 0 1 2` for the other variants.

On repeat 102, mean RMSE was €152.40 for the scheduled model, €152.44 with transport terms, €152.67 with income/hotel terms and €152.56 with both. For the income/hotel model, long-trip RMSE still fell from €591.97 to €590.01, while the 215 unusual lodging cases rose from €301.15 to €302.13. Retain the frozen selective model for the scheduled submission.
