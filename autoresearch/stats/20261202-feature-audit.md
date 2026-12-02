# Which features earn their place in the submitted model?

The four-member model at `ab13a71` averages €155.31 RMSE across 15 grouped development folds (fold SD €14.25). The audit uses 4,823 development trips. Repeated splits reshuffle the same trips. The lockbox and competition test were excluded.

## What the model uses

The [complete ranking](20261202-current-feature-ranking.csv) covers all 92 raw inputs (including the two discarded constants), three engineered tree inputs and seven overlapping blocks. It averages three shuffles on each of three held-out folds of repeat 100 (2,904 trips). Raw-field shuffles rebuild dependent features. Engineered-only shuffles alter one tree input while holding the cost prior and other features fixed. Positive values measure how much the fitted model's RMSE rose.

The strongest individual fields were nights (+€287.03), main accommodation (+€83.79), destination region (+€76.91), destination province (+€39.47), residence region (+€30.00), lodging spend (+€21.22) and main transport (+€20.58). Jointly shuffling lodging fields cost €225.92. The derived lodging regime alone cost €28.23 and distance €16.52. Blocks overlap, and adding these effects would double-count shared information.

65 raw fields gave an absolute change below €1. These include two constants, the transport booking answer (+€0.41), satisfaction (−€0.44) and transport booking lead time (−€0.47). A near-zero individual result can arise from another feature conveying the same information. Negative values this small provide weak grounds for deleting a field.

## Does the signal survive among similar trips?

The [conditional shuffle](../conditional_relevance.py) changes each selected field or block only within strata built from other observed trip characteristics. Each fold uses five shuffles. Intervals cover the middle 95% of 1,000 paired bootstrap draws over distinct predictor groups within folds, conditional on the three fitted models and their validation rows. They omit retraining and feature-selection uncertainty. The changed percentage counts trips whose answers actually changed. Uncommon channels and foreign destinations have relatively few eligible swaps.

| Field shuffled | Held constant | Changed | RMSE increase | 95% interval |
|---|---|---:|---:|---:|
| Nights | Region, lodging market status | 89.7% | €219.11 | €204.34 to €234.04 |
| Main accommodation | Region, lodging market status, night band | 51.2% | €6.23 | €4.09 to €8.37 |
| Destination region | Domestic/foreign, transport, lodging market status, night band | 3.4% | €39.26 | €28.08 to €51.05 |
| Transport booking | Region, transport mode, booking answer missingness | 9.0% | −€0.01 | −€1.01 to €1.04 |
| 26 activity flags together | Region, lodging market status, night band, block missingness | 87.3% | €2.07 | €0.60 to €3.58 |
| 6 travel-companion flags together | Same as activities | 76.7% | €0.41 | −€0.18 to €1.08 |

The model distinguishes international regions even among trips with comparable transport, duration band and lodging. Its use of activity answers is small but detectable under this comparison. Companion answers and the precise booking answer have uncertain incremental value. These tests describe model reliance under the specified swaps. Retraining can transfer weight to correlated fields.

## Raw-to-feature checks

- All 4,237 Spanish trips received finite distances. All 586 trips abroad have an unknown distance. For 433 domestic trips the two geographic reference points coincide, producing zero. The feature measures approximate distance between region and province reference points. Foreign trips receive zero contribution from the linear distance term in the cost prior, with destination effects still active.
- All five observed non-market lodging labels match the mapping. There are 2,696 non-market trips. Main lodging and destination region are recorded for every development row. Nights range from 1 to 91.
- Of 4,823 trips, 243 have the entire activity block unanswered and 80 have the entire companion block unanswered. Neither block has partially unanswered rows. The count experiment explicitly distinguished an unanswered block from zero affirmative answers.
- The derived transport booking channel puts six “A través de web o App” answers in the same other category as 79 “No sabe” answers. The 672 direct-online answers containing the typo “travñes” are recognized, and the 3,818 unanswered bookings remain separate. The original response stays available in every model. Giving the six web bookings an explicit category had mixed validation effects.
- Across 14,469 primary validation appearances, booking-by-region had zero unseen combinations, payer-by-region had nine, the lodging regime had four, and the detailed destination/transport/package regime had 66. Fold-specific handling of unseen levels matters most for the detailed trip regime.

## Decisions after retraining

Each row changes the cost-corrected LightGBM while retaining the other members of the blend unless explicitly marked. Scores are mean fold RMSE in euros. Lower is better. The additional five folds use a different assignment of the same development trips.

| Change | Standard 15 folds | Additional five |
|---|---:|---:|
| Submitted baseline | 155.31 | 155.30 |
| Remove domestic distance from cost prior and correction | 156.47 | 156.55 |
| Remove route/booking and route/payer interactions | 155.81 | 155.37 |
| Give the six unspecified online bookings a separate category | 155.36 | 155.04 |
| Remove activities | 155.37 | 155.40 |
| Remove companions | 155.17 | 155.44 |
| Remove activities and companions | 154.96 | 155.33 |
| Replace the 32 flags with two counts | 155.08 | 155.70 |
| Add lodging regime × trip-stage answer to the cost prior | 155.95 | 155.19 |
| Remove activities and companions from all four members | Unmeasured | 155.78 |

Full-ensemble removal worsened four of five folds. Keep the 32 individual flags for now. Removing distance from the cost member worsened every repeat, including the additional partition. Removing both route interactions also worsened every repeat, although the additional difference was only €0.08. Across all candidates, none met the €0.50 primary improvement threshold and transferred to the additional partition.

## Main accommodation and lodging spend describe different things

Of the 4,823 trips, 95 report non-market main lodging and lodging spend, and 120 report market main lodging and no lodging spend. Their held-out RMSEs are €319.68 and €312.11. Together they are 4.5% of trips and 18.3% of the submitted model's squared error, averaging each trip's three held-out squared errors. The survey asks about the main accommodation and records spending for the trip as a whole. A package or another stage can explain why the two answers differ. Among the 215, 122 indicate lodging included in a package, 94 indicate trip stages and 19 indicate both. Keep the recorded answers intact. The survey does not give the price or duration of each lodging arrangement.

Adding the trip-stage answer crossed with the existing lodging regime increased RMSE from €315.48 to €319.99 on those 215 trips and from €622.03 to €628.88 on the 71 long trips outside Europe. It worsened all three primary repeats. Keep the existing lodging regime. A remaining hypothesis is that package inclusion changes how spending accumulates with duration for some lodging arrangements. Any follow-up should pool across regions, distinguish who paid and what was included, and check the full validation metric as well as the expensive subsets. The earlier global package-duration curvature already worsened validation.

## Reproduction

Run from the repository root with the competition training file in its usual location. The ablation command fits both sides from scratch. During the audit, verified cached held-out predictions accelerated the comparisons. Supply a mode from the table in the CLI help and use `--whole-blend` with `both` for the four-member removal.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/feature_relevance.py /tmp/travel-ranking.csv
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/conditional_relevance.py
uv run --locked --extra xgboost --with lightgbm --with catboost autoresearch/feature_ablation.py distance
```
