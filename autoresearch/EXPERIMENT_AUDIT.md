# Which experiments should we trust before changing the travel-spend model?

**1 December 2026 · Code snapshot 8aa39a3 · Development data only**

The first fix should be to make the scored ensemble reproducible from its recipe. The current cache can silently score an old CatBoost inside a new blend, while the submission script fits the new CatBoost. The second fix should be to score the prediction procedure we actually intend to use. On the very same CatBoost predictions, three defensible calculations give **€166.25, €169.12 and €170.09**. That gap exceeds many of the improvements recorded in the experiment logs.

I read both earlier reports, traced the training, caching, scoring and submission paths, and replayed the grouped development folds against existing predictions. Changes in Claude's active checkout and its local logs are point-in-time observations. All new comparisons below used existing development predictions, with no training jobs or leaderboard feedback.

## 1. A successful CV run can describe the wrong ensemble

In `oof_cache.py`, the file name specifies a member such as `cat`. Its entry key hashes only the ordered validation positions after the development index is reset. A change to the loss, duration transform, preprocessing, training rows, seed, library version or bag count can preserve every key. `load` also memoizes the dictionary for the lifetime of the process. A rerun with changed code can therefore succeed and print a plausible score for a hybrid of old and new recipes. A changed row order can cause a more serious prediction-to-trip mismatch if positions still match.

This risk was observable during the audit. The active tree had moved the shared scale from `n+10` to `sqrt(n+5)` and XGB from Gamma to Tweedie 1.7. At inspection, both top-level CatBoost caches were byte-identical to their archived single-fit counterparts. The square-root CatBoost run log was incomplete. This establishes that those cache names still returned the old arrays at that moment. It does not identify any particular logged score as corrupted. The snapshot's XGB already bags three seeds, while its CatBoost fits one. The earlier reports describe the same €169.70 XGB as both bagged and single-seed. Treat its seed attribution as unresolved.

There is also a clean-checkout failure. `submit_blend.py` fits both CatBoosts on full train, then calls `load("cat")` and `load("cat_rmse")` just to insert their test predictions. On this fresh worktree neither file exists, so the first lookup would assert **after both expensive fits**. The snapshot also advertises an XGBoost extra that its tracked `pyproject.toml` does not define. The active checkout has dependency changes in progress.

**Repair and acceptance test.** Pass freshly fitted member predictions directly to the same averaging function used in CV. Reserve disk caches for development. Store the recipe, dependency versions, data fingerprint, ordered train/validation identities and seeds with each cache, and reject mismatches before fitting. Write the finished archive via atomic rename. Prove that changing only the duration power invalidates the Cat caches and that a clean checkout with the documented dependencies can produce predictions without a development cache. Record member names and weights with each submission; the historical CSV name alone cannot establish its contents.

## 2. Three RMSEs answer different questions

| Cached member | Mean of 15 fold RMSEs | Pooled row RMSE across 3 repeats | RMSE after averaging each trip's 3 predictions |
|---|---:|---:|---:|
| Cat Tweedie | 169.12 | 170.09 | 166.25 |
| Cat RMSE | 172.23 | 173.10 | 169.57 |
| KNN | 182.46 | 183.51 | 180.41 |

The first column reproduces the harness. The second gives every held-out trip prediction equal weight before taking the square root, as the competition does for one submission. The last measures an ensemble of fits from different training subsets. For Cat Tweedie, averaging removes **1,289.99 euros²** of mean within-trip prediction variance, exactly the difference between the squared second and third scores up to rounding. Three seeds on the full dataset change the randomness but share the training rows. That recipe has no demonstrated entitlement to the same reduction.

**Decision.** Preserve mean ± SD across folds for the course. Also log pooled euro RMSE per repeat and its paired change against a frozen baseline. If the intended submission averages training subsets, evaluate that ensemble inside each outer training fold. Fold SD describes variation between folds. Dividing it by the square root of 15 would ignore the overlapping training sets and repeated evaluation of the same trips.

## 3. Member value depends on what is already in the blend

I compared predictions within each repeat before aggregating squared errors. The intervals below use 3,000 paired resamples of the 4,489 development groups, holding all predictions fixed. Each sampled group contributes every member row and all three repeats. Negative changes favor the addition.

| Change | Baseline → candidate pooled RMSE | Change | Conditional 95% interval |
|---|---:|---:|---:|
| Cat Tweedie → equal mean of both Cat losses | 170.09 → 168.11 | −1.98 | [−4.86, +1.00] |
| Both Cats → 90% Cat pair + 10% KNN | 168.11 → 167.10 | −1.01 | [−2.05, +0.02] |

The 10% KNN change was −1.04, −0.83 and −1.18 euros in repeats 0–2. Removing the single group with the largest absolute pooled squared-error change left −0.62, −0.55 and −1.00. América accounted for about 940,000 euros² of improvement, Spain for 503,000, while Africa worsened by about 360,000 (sums over trips, averaged over repeats). That is enough heterogeneity to warrant reporting destination-level contributions. Fitting destination-specific weights to these small slices would reuse the evidence that suggested them.

The earlier −€0.09 KNN result uses a four-tree baseline and repeat-averaged predictions. Both findings can hold. The operational question is whether KNN or RF improves **the ensemble that will actually ship**. Freeze that recipe, replace or remove one member at a time, and compare paired errors at identical seeds and folds. The full five-member ablation needs aligned HGB, RF and XGB predictions. The three available caches alone cannot settle it.

**Low priority for global calibration.** Cat Tweedie underpredicts by €7.54 on average, yet even the best constant offset chosen with all development labels only improves pooled RMSE by €0.17. For the Cat pair the ceiling is €0.04. This follows directly by subtracting squared mean residual from MSE. Large positive residuals in the highest *observed-target* decile are also expected when conditioning on the outcome. Diagnose calibration by held-out *predicted* spend and observable trip characteristics before proposing a correction.

## 4. Correct the experiment interpretation before spending compute

- **Duration and weighting moved together.** With scale s, squared loss on y/s weighted by s² exactly recovers squared euro loss. Gamma deviance is invariant when both outcome and mean are divided by s. Multiplying it by s² instead imposes an explicit duration preference. For Tweedie power p, homogeneity gives an effective euro-deviance weight of sᵖ under that same recipe. Changing the exponent alters the extrapolation curve, relative row influence and absolute regularization scale together. Compare a two-by-two of old/new prediction scale and old/new weight schedule at fixed objective and normalized total weight. Include the historical unnormalized incumbent as its own control. Inspect the long-duration slice defined on dev before fitting. The label of a 174-night test trip is unknown.
- **The earlier XGB Hessian bound is too strong.** For Gamma with log mean, the per-row second derivative is proportional to w·y/μ. Small y/μ can produce a Hessian below 12 even when w exceeds 121. Large raw weights can weaken regularization, but a minimum leaf size cannot be inferred from minimum weight. Under fixed objective, compare normalization with proportional rescaling of both lambda and min_child_weight as an equivalence control, then tune those two separately. Inspect actual leaf counts and Hessian cover. Changing both penalties implicitly and observing a worse score cannot identify which one mattered.
- **Feature dilution is an untested explanation.** At a fixed sampled fraction, adding columns leaves a given predictor's marginal inclusion probability approximately unchanged, up to rounding. Extra proxies can change joint availability, competition for splits and regularization. A bundled feature result cannot distinguish these effects. Compare a single prespecified feature block with and without column sampling, with identical seeds. Rank it on incremental blend RMSE. The live tree log already records a province-rate encoding trial; recover its smoothing and fold construction before repeating that proposal.
- **KNN's leave-one-out residual is only partially held out.** In train.py each training row contributes its own target band to its category profile. The learned metric also saw training targets before stage two computes the diagonal-masked distances. Outer validation remains held out. The concern is distorted training residuals for the second metric. In repeat 0 fold 0, 57 of 3,591 deduplicated training rows had a raw categorical level appearing at most five times, including three singleton rows. Verify stage two against residuals produced with both profiles and metric fitted inside inner grouped splits. Compare stage two disabled as the cheaper control. The counts measure exposure, not the expected RMSE gain.
- **A failed residual learner tests one learner.** The active results log interprets negative residual R² as exhausting the available signal. A weak residual fit can also reflect low sample size, unsuitable features or a change in the residual distribution between training and inference. For any proposed second stage, build inner OOF residual targets using only outer-training groups. Test the resulting predictions on the outer validation groups. Simply splitting a table of previously computed OOF predictions can allow outer validation labels into the base fits used to train the second stage.
- **The sweep ledger mixes different units.** The forest sweep's 176 rows comprise a boosting baseline and 25 forest configurations at seven blend weights. The refinement writer records only the best weight from up to five tried per candidate. Its 73 logged scores range from 175.2494 to 175.6248, wider than the earlier claimed 175.25–175.45. Tree-log rows also include informational notes and standalone scores. Hence 667 logged rows measure neither independent tests nor model fits. Preserve every candidate comparison, its parent recipe, and whether the score describes a member or the ensemble.
- **Statistical significance after selection is overstated.** Resampling fixed OOF predictions measures sensitivity to the sampled trips. It leaves out retraining, split choice and the earlier search that selected the comparison. Likewise, an interval crossing zero leaves both improvement and deterioration plausible. Requiring all repeat signs and a nominal bootstrap threshold after more searches does not restore an untouched test set. In particular, three random repeats reuse the same difficult trips.

## 5. Order of work after the active runs finish

1. **Reconcile the incumbent.** Freeze code, environment, component cache fingerprints and blend arithmetic together. Replay each cached member and the complete blend on one named outer fold. Require fresh-vs-cached agreement within declared numeric tolerance before interpreting another difference below one euro.
2. **Choose the comparison before the next search.** Keep identical-predictor groups together; preserve the existing lockbox boundary. Freeze one baseline, a short candidate list, and a pooled euro-RMSE decision rule. If selecting weights or hyperparameters, do that within each outer training partition and score the entire selection procedure on its outer fold. Historical exposure of these rows still limits claims of independent confirmation.
3. **Run the duration/weight ablation on one family.** HGB has the earlier all-repeat duration result and is a sensible first choice. Report the full-blend paired difference, three repeat deltas, and how much the most influential group changes the conclusion. Advance the winning recipe to XGB only if the ensemble benefits. Keep the two objectives separate when explaining why.
4. **Spend the remaining budget on marginal diversity.** Start with removal tests for RF and HGB. Compare one fixed small KNN or Ridge contribution with the strongest reduced blend. If two recipes are effectively tied on this evidence, choose the one the team can reproduce and defend.

### Replay notes and limits

Use the snapshot's prepare._split(), discard lockbox rows, reset the development index, and iterate prepare._folds(groups, repeat) for repeats 0–2. Place each cached prediction vector at its validation positions using oof_cache.fold_key. SHA-256 prefixes of the inspected archives were 1b189e31e0be (Cat Tweedie), 07c3a0ca140e (Cat RMSE), and 16148f673a79 (KNN). For the intervals, sum repeat-mean squared errors by group for both recipes, draw 4,489 group indices with replacement using NumPy default_rng(2026) for each comparison, divide by the sampled row count, take both square roots and difference, then take the 2.5th and 97.5th percentiles. Local caches and sweep ledgers are outside the tracked snapshot, so identify them by content when repeating the analysis.

The report establishes score and implementation discrepancies and quantifies several candidate effects on development predictions. Fresh full-blend replay, nested selection, model retraining, and final generalization remain unverified. The previously documented duplicate-record concern remains subject to teaching-staff guidance; this investigation used grouped development evaluation throughout.

## 6. Follow-up findings from a second pass

### The newer CatBoost improves the average while losing on most trips' duration range

During the next inspection, the Cat Tweedie cache changed from SHA-256 prefix `1b189e31e0be` to `a2033347bca1`. Its first six fold scores match the square-root run log. The archive lacks a recipe manifest, so the comparison below is between two identified prediction arrays. Attributing the entire difference to a single parameter would require a controlled refit. Both arrays cover exactly the same development folds.

| Development subset | Trips | Earlier pooled RMSE | Later pooled RMSE | Change |
|---|---:|---:|---:|---:|
| All trips | 4,823 | 170.09 | 168.97 | −1.12 |
| Up to 30 nights | 4,682 | 155.11 | 155.78 | +0.67 |
| 31 nights or more | 141 | 436.68 | 413.32 | −23.36 |

The pooled change by repeat was **+1.71, −3.21, −1.85**. The paired group-bootstrap interval was **[−6.05, +3.61]** using the replay procedure above. Duration cutoffs matter: pooled RMSE *rose* by €1.44 on the 358 trips lasting 21 nights or more. An individual 31-night trip contributed about 1.90 million euros² of deterioration, even while the 31+ group improved overall. These are exploratory slices. The mean supports keeping the candidate in the comparison. It gives little basis for imposing its scale on every member.

The partner changes the conclusion, too. Holding the archived Cat RMSE member fixed and replacing only Cat Tweedie improved the pair from €168.11 to €166.41. Compare that exact replacement in the five-member blend before paying for five simultaneous recipe changes.

### An inexpensive alternative actually adds some diversity

I fitted a fixed Ridge baseline on the same 15 grouped development folds without tuning it. It predicts spend divided by sqrt(nights + 5), using squared-loss weights proportional to nights + 5 normalized to mean one within each training fold. Fold-fitted one-hot encoding uses an explicit missing category and ignores unseen levels. Inputs were PAISDEST, ALOJAPRIN, TRANSPRIN, GASTO_ALOJA, GASTO_PAQ, TIPOVIAJ, INGR_HOG, NESTR_PPAL, GASTO_BAREST, GASTO_ACT and PAQUETE, plus destination crossed separately with accommodation and transport. Ridge used alpha 10, the LSQR solver and an intercept. Predictions were restored to euros and floored at zero.

Standalone pooled RMSE was **€215.24**. Its residual correlation with the archived Cat pair was **0.732**. Adding a fixed 10% Ridge share improved the pair from **€168.11 to €167.67**, with paired repeat changes of **−€0.19, −€0.88 and −€0.25**. The existing 10% KNN comparison still had a better point estimate (€167.10). This supplies a cheap benchmark and a concrete example of why ranking candidates by standalone RMSE can discard a useful member. The €0.44 is exploratory, and contribution alongside RF and XGB remains unknown.

### KNN learns a different predictor from the one used at inference

In train.py, learn_weights optimizes a softmax over all eligible reference trips with temperature T. Prediction truncates the pool to 20 neighbors and uses temperature 4T; stage two uses 30 neighbors. At the initial metric, in repeat 0/fold 0, the training kernel put a median **32.1%** of its mass on the nearest 20. Across 256 training queries with self excluded, switching formulas moved the euro prediction by **€56.93** in mean absolute terms. This measures a difference between two predictions at initialization, not validation error. Reproduction used the 3,591 deduplicated reference rows, CPU generator seed 2026, the initial feature weights and T = 1.5902.

There is also a broken control: LEARN_WEIGHTS=False returns a missing temperature, which the prediction kernel then multiplies by four. First compute a valid temperature for the frozen-distance control. Compare it with the current surrogate and with an objective using the deployed neighborhood and width, under the same split, seed and feature representation. Inspect the retained mass again at the learned weights. The surrogate may still regularize better.

### Some seemingly new features duplicate information or encode the wrong meaning

- **Satisfaction.** All 1,756 development trips missing GRADO_SATISF also lack FIDELIDAD_DEST. Both are observed on the other 3,067 trips, with zero discordances. SATISF_NA therefore gives a model another representation of information already available. Test it as a representation change. KNN median imputation also puts missing satisfaction on the same numeric value as a genuine rating of nine, so the categorical distance determines how well these cases stay distinct.
- **Activities.** KNN's N_ACTI assigns zero both to 243 trips with every activity field missing and to 209 fully answered trips recording no activities. The raw flags still distinguish them, but the count discards that distinction while the 26 correlated distances can count the same absence repeatedly. Compare an explicit unknown count and a single normalized activity-block distance with the current representation before deleting individual high-signal flags.
- **Packages.** “No transport expenditure” captured only 53 of the 118 dev trips reporting package-included transport. Another 65 package trips still reported transport spending. Six of the 59 no-spend trips lacked an affirmative package-transport response. Keep the two survey answers distinct when constructing features. Similarly, 95 trips in nonmarket accommodation reported lodging spend and 120 market-accommodation trips reported none. Lodging type and payment answer different questions.
- **Unseen categorical levels.** Only 12 of 14,469 development row-repeat predictions encountered any raw level unseen in that fold's training set. They contributed 0.19% of archived Cat Tweedie squared error. Even perfect predictions on those cases alone would lower pooled RMSE by only about €0.16. This bound applies to changing predictions solely on those rows. It leaves open improvements to pooling *rare but observed* categories.

### Two historical comparisons would send the next experiment in the wrong direction

**CPU versus CUDA.** After removing the device setting, only one of 65 recipes in the CPU XGB sweep matched one in the CUDA sweep. That common baseline scored 189.469 and 189.321 respectively. Comparing sweep minima of 177.83 and 178.77 cannot distinguish a hardware effect from the different hyperparameters tried. Replay identical finalists if hardware choice matters. The run ledger also resolves part of the €169.70 provenance question: it lists 169.70 as the first seed in commit 3c6357c's single-fit trio; commit 381bb4f's bagged trio was 169.44/170.51/170.25. An archived prediction vector still needs its own fingerprint.

**R notebook versus Python KNN.** The notebook compares 96 settings (three feature sets, two targets and 16 neighborhood sizes) on grouped folds from the full training set. Python uses repeated folds on the 4,823-row development subset. The two headline scores cannot measure the gain from the algorithm alone. Within the R notebook, dummyVars learns levels on all training rows before CV and uses fullRank=TRUE, then preProcess scales the dummy columns. For a dummy of prevalence p, a mismatch contributes approximately 1/[p(1−p)] to squared distance: about 101 at 1% prevalence versus 4 at 50%. Dropping the reference dummy also makes distance depend on which category is the reference. The rise from €282.4 with 70 columns to €344.5 with 384 therefore cannot establish that the additional features are uninformative. Compare both encodings on identical grouped folds, with fold-fitted levels and continuous-only scaling. The full-data course EDA also means the historical Python lockbox has limited independence from any feature ideas inherited from that EDA.

Finally, stats.py labels the model chosen for presentation as the best public-Kaggle version, while its generated summary says public scores played no role in selection. NOTES.md records a dev-plus-lockbox decision. These artifacts disagree about the selection rationale. Reconcile the dated decision with the team before the oral presentation, and keep subsequent model selection tied to development evidence.

**Priority after this pass.** Freeze and compare the old and new Cat predictions in the actual blend first. Use the fixed Ridge contribution as a low-cost comparison. Spend KNN engineering time on aligning the optimization and prediction kernels only if the existing KNN still improves that blend. No subsequent live-run result is assumed here.

### A narrower feature experiment justified by the residuals

The 215 trips where lodging type and reported lodging spend diverge deserve a dedicated check. On the equal archived Cat pair, they represent **4.46% of development trips and 21.0% of squared error**. Metrics below pool held-out predictions across repeats and use actual minus predicted spend for the bias.

| Lodging type and spend response | Trips | RMSE | Mean signed error | Share of all squared error |
|---|---:|---:|---:|---:|
| Market accommodation, no lodging spend | 120 | €376.3 | +€14.2 | 12.5% |
| Nonmarket accommodation, lodging spend reported | 95 | €349.5 | −€10.1 | 8.5% |

After excluding América, África, Resto del mundo and affirmative package transport, **116** such trips still account for **6.32%** of total squared error. The high loss extends beyond the long-haul cases highlighted in the earlier reports. The small signed errors suggest limited benefit from shifting either whole subgroup up or down. As a focused trial, cross lodging type with spending flag and package inclusion, preserve the original answers, and compare the full blend with and without that single feature block. Record subgroup SSE as well as overall euro RMSE. These categories describe legitimate survey answers; preserve the observations.

Across the Cat pair, **59 of 4,489 development groups account for half the squared error**, and ten account for 26.42%. For future candidate comparisons, report which groups dominate the *change* in squared error as well as the absolute error. Those quantities answer different questions. Retain all groups and their original row weights in the primary score.
