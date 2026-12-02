# Why 71 long trips account for almost a quarter of squared error

The cost-corrected distance blend (`ef20f1d`) had €630.11 RMSE on the 71 development trips outside Europe lasting more than 14 nights. This analysis uses three held-out predictions per trip, respects exact-predictor groups, and excludes the competition test and the previously used lockbox. The [local review script](../long_trip_errors.py) reproduces the error decomposition and writes the 71 rows with their survey fields, observed spending, three predictions, and contribution to squared error in the ignored processed-data directory.

## Spending scale and unusual trips

| Baseline measure | 71 trips | Other 4,752 trips |
|---|---:|---:|
| Mean observed spend | €2,688 | €477 |
| RMSE | €630.11 | €137.78 |
| RMSE divided by root-mean-square observed spend | 20.65% | 20.73% |
| Mean absolute error divided by mean spend | 17.57% | 15.65% |

Large euro errors are partly a consequence of large spending. Difficulty also persists among similarly priced predictions. For trips predicted at €1,000–€2,000, the 15 cohort trips had €659 RMSE, compared with €263 on 447 other trips in that band. At €2,000–€3,000 the figures were €670 on 15 trips and €577 on 50 others. At the highest prices there are few comparable trips elsewhere in development data.

The model underpredicted 34 trips and overpredicted 37, averaging each trip's three held-out predictions first. The worst five trips contributed 41.0% of cohort squared error and the worst ten contributed 59.7%. Eight to ten of those same ten ranked in the worst ten in each repeat. Variation in a trip's prediction across the three training splits accounted for 3.8% of cohort mean squared error. Most error persisted across splits.

Five trips had zero training examples on every repeat with the same destination region, exact transport mode, market versus non-market lodging, and package answer, even allowing **any** duration. They contributed 32.6% of cohort squared error. The largest miss was a cruise recorded with free main lodging and transport included in a package. A work commute with hotel accommodation and a package holiday with a different set of inclusions also had large underpredictions. These are distinct ways an expensive trip can be unusual. The raw survey records main transport, main lodging, payer and spending flags, but supplies no airfare, nightly bill or individual package price. All 71 have `Extranjero` for both destination province and autonomous community.

## What the raw destination labels tell us

| Destination label | All development trips | Over 14 nights | Mean observed spend on long trips | Baseline prediction bias on long trips | Recorded transport payer, all lengths | Transport booked via agency website, all lengths |
|---|---:|---:|---:|---:|---:|---:|
| Spain | 4,237 | 521 | €739 | −€5 | 123 | 38 |
| Rest of Europe | 437 | 49 | €1,365 | +€54 | 14 | 22 |
| Africa | 60 | 24 | €1,161 | +€19 | 0 | 5 |
| America | 46 | 26 | €3,230 | −€33 | 3 | 6 |
| Rest of world | 43 | 21 | €3,761 | −€194 | 2 | 7 |

Pooling all three non-European regions as a **main destination predictor** would obscure large differences. Both candidate recipes retain the original five-level destination and its existing interactions. Pooling was tested only for two additional interactions in the cost prior. Spain and the rest of Europe are separate in both recipes.

## Experiments

Online travel-agency transport bookings were underpredicted by €501 across eight long trips outside Europe and €101 across ten shorter trips outside Europe. A recorded transport payer was associated with underprediction of €1,342 for two long trips and €229 for three shorter ones. These small exploratory groups motivated testing, and do not establish that the booking channel or payer causes the difference.

All rows below use the same 15 grouped development folds. The target metric is mean fold RMSE in euros. The 71-trip metric pools their squared errors across repeats. Only the LightGBM cost-correction member changes. Other members' held-out predictions are shared.

| Change versus the original single-seed correction | Overall RMSE | 71-trip RMSE |
|---|---:|---:|
| Baseline | 156.09 | 630.11 |
| Route region × transport booking channel | 155.92 | 627.20 |
| Route region × recorded transport payer | 155.79 | 624.70 |
| Coarse region × air/sea/land × lodging market status | 155.91 | 629.41 |
| Raise correction weights from square root of estimated cost to estimated cost | 155.96 | 630.04 |
| Booking and payer interactions, original seed | 155.59 | 624.92 |
| Two seeds, original features | 155.81 | 626.86 |
| Two seeds, booking and payer interactions with pooled non-European effects | 155.31 | 622.03 |

With two seeds, adding the two interactions improved standard CV by €0.50 versus the same two-seed control. On the additional grouped five-fold partition of the same trips, that matched gain was only €0.08 (€155.37 → €155.30). Against the original single-seed incumbent the full change gained €0.78 on standard folds and €0.32 on the additional partition. On the 71 trips it improved 41 trip-level mean squared errors; heavy individual misses remain. A 2,000-resample paired bootstrap over distinct predictor groups gave intervals of −€1.42 to −€0.27 for the overall pooled RMSE change and −€16.18 to −€0.67 for the cohort. These intervals condition on fitted predictions and omit model selection uncertainty.

## Does keeping all five regions in the two new features work better?

Only the region used for the booking and payer interactions changes in this comparison. Both models have two LightGBM seeds and retain all five original destination labels everywhere else.

| Geography for the two interactions | Standard 15 folds | Additional five folds | 71 trips, standard folds | 71 trips, additional folds |
|---|---:|---:|---:|---:|
| Spain / rest of Europe / outside Europe | €155.31 | €155.30 | €622.03 | €604.06 |
| All five survey labels | €155.85 | €155.03 | €629.80 | €602.36 |

Pooling won each of the three standard repeats; separating the regions won the additional repeat. On the standard repeats, the pooled versus separate RMSEs for the long trips were €582 vs €588 in Africa, €681 vs €694 in America and €588 vs €592 in the rest of the world. The small extra-fold reversal rules out a confident claim that pooling always wins. The selected recipe keeps the pooled interactions on the primary repeated score. The main destination remains detailed.

The practical distinction is between the usual cost of a region and how much additional cost a particular booking or payer predicts within it. The data support estimating different usual costs. There are only five payer-observed trips in the entire non-European development sample, so estimating separate payer effects is much more uncertain. The new recipe improves the 71-trip RMSE by roughly 1.3%. A substantially larger gain remains unverified.
