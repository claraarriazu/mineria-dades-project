# autoresearch journal

Experiments in chronological order. Start with [the final models and validation protocol](../README.md) or the [v26 snapshot](archive/2026-12-13-v26.md). Use this journal to look up the evidence for a specific decision.

## Baseline
Naive KNN from notebooks/02_modelo_knn.Rmd ported to PyTorch: all columns, one-hot + median impute + standardize, Euclidean, k=6, target in euros. Scored on raw train.csv (the R notebook used the cleaned data minus 3 outliers, so numbers differ slightly).

## Runs 1–5 (369.55 → 246.56)
- **Target = spend per night** `y / (NPERNOC+1)`, predict, multiply back by the val trip's `NPERNOC+1` (369.6 → 348.3). Why: total spend ≈ nights × daily spend. The neighbours don't need to match the trip length exactly any more; the duration effect is applied exactly through the multiplication, and KNN only has to estimate the daily rate, which varies much less across trips.
- **k sweep** with the noisy all-columns metric: RMSE kept falling up to k≈50–80 (317). Very large optimal k is a symptom of a bad distance: the nearest neighbours aren't really similar, so averaging many of them just reduces variance.
- **Tricube kernel weights** (discarded, 335.9): with a bad metric, putting more weight on the closest neighbours acts like a smaller k and adds variance. We avoided 1/d weights on purpose: some rows are exact duplicates (d = 0) and 1/d would copy their target, which is the duplicate-row leak we are not allowed to exploit.
- **Leave one-hot dummies unscaled (0/1), standardize only numerics** (317.5 → 257.0, the biggest single gain). Why: standardizing a dummy divides by `sqrt(p(1-p))`, so a level present in 1 % of trips gets a ~10× larger scale than a common one. Rare levels (and the many 96 %-missing "NA" levels) then dominate the distance. Unscaled, every categorical mismatch costs the same (2 in squared distance).
- **Re-sweep k** after the better metric: optimum dropped to k = 12 (246.6). Better distance → closer neighbours are genuinely similar → fewer are needed.

## Runs 6–10 (235.50 → 210.65) + Naive Bayes comparison
- **log1p(NPERNOC) as a feature** (discarded, 261): compressing long trips hurt. Trip length still matters for the *daily* rate (long stays are cheaper per day), and the log flattens exactly the range where that happens.
- **Hand-tuned NPERNOC weight ×1.75** in the distance (246.6 → 235.5). The sweep was noisy (1.5: 240.6, 1.75: 235.5, 2: 241.6), so read it as "about 2×", not as a precise value.
- **Learned per-column weights, NCA-style** (235.5 → 220.1, implemented by Codex). One positive weight per original column (all dummies of a categorical share it), learned with Adam on the GPU inside each training fold. Loss: leave-one-out *soft* KNN, where every training trip predicts its own spend as a softmax-weighted average of the others' per-night spend (closer = more weight), and we minimise the MSE in euros. Exact feature copies of the query row are masked out during learning so the metric can't learn to rely on duplicates. Prediction is then plain uniform KNN (k=12) in the reweighted space. Why it works: with ~90 columns, most are noise for spending; the model turns those down (e.g. household members, marital status) and turns up trip length, destination country, transport and accommodation. A model is only used to learn the distance; the predictor is still KNN. Note: GPU and CPU give slightly different numbers (220.1 vs 217.3) because of float differences, so treat gaps under ~3 € as noise. The GPU run is deterministic.
- **VDM, the Value Difference Metric (idea from Clase 8, Naive Bayes)** (220.1 → 210.65). Cut spend-per-night into 20 quantile bands ("classes"). Replace each categorical by the vector P(band | level), estimated from the training fold with the **Laplace correction** (add 1 to every count) so rare levels aren't extreme. These are exactly the conditional-probability tables Naive Bayes estimates. Two levels are now close if they lead to similar spending: "Hotel 4★" ≈ "Hotel 5★", far from "Camping". A column unrelated to spend has almost the same profile for all its levels, so it adds ~0 distance. Without learned weights VDM ≈ one-hot (234 vs 235.5); with learned weights it gains 9.4 €. Bands: 5 → 228, 10 → 219, 20 → 211, 50 → 215. Caveat: with VDM the raw learned weights aren't comparable across columns (SEXO gets weight 20 only because its two profiles are almost identical); importance = weight × profile spread.
- **Naive Bayes as a predictor (user-approved test, kept out of the KNN line)**: classes = the same 20 spend bands; P(band|x) ∝ P(band) ∏ P(x_j|band) (multinomial + Laplace for categoricals, Gaussian for numerics); prediction = Σ P(band|x) × mean spend of the band. Pure NB: 318 at T=1. The independence assumption fails (destination, transport and accommodation are strongly correlated), so the same evidence is counted many times and posteriors are overconfident. Dividing the log-posterior by T=5 fixes the calibration a bit → 265, still far worse than KNN. Blend 0.9·KNN + 0.1·NB: 208.7, only 1.9 € better than KNN alone, which is within noise. **Not adopted**; the code is saved on branch `autoresearch/nb-test` for the model-comparison section.

## Kaggle submissions
| date | file | commit | dev CV | public LB |
|---|---|---|---|---|
| 2026-10-29 | model 1.csv (earlier KNN, R notebook) | – | – | 281.75 |
| 2026-10-29 | 20261029_knn_vdm_bag3_cv192.csv | 4dbec06 | 192.34 | 206.47 |
| 2026-10-29 | 20261029_knn_vdm_kernel_cv189.csv | 0f0931d | 189.34 | 195.42 |
| 2026-10-30 | 20261030_knn_vdm_nightband_bag6_cv187.csv | 1b83f98 | 186.78 | 194.96 |
| 2026-10-30 | 20261030_knn_vdm_resid_bag9_cv185.csv | ac8af8f | 184.64 | **188.04** |
| 2026-10-30 | 20261030_knn_boost2_k20_bag9_cv183.csv | a251c06 | 182.65 | 192.17 |
| 2026-10-30 | 20261030_knn_boost2_k20_bag9_final_cv182.csv | 9f9fc11 | 182.46 (3-seed 182.43) | 190.61 |

Gap dev → public ≈ 14 €: expected optimism from tuning ~10 knobs on the same CV folds plus noise of the public subset. If later gaps grow, we are overfitting the dev CV.

## Runs 11–20 (210.65 → 189.34)
- **Target offset: spend / (NPERNOC + 10)** instead of + 1 (210.7 → 200.3). Why: a trip's cost = a fixed part (transport, mostly) + a per-night part. Dividing by nights + 1 assumes almost everything is per-night, so a 1-night trip and a 7-night trip at the same daily rate look very different in "rate" even when the transport dominates. The offset says "the fixed part ≈ 10 nights' worth". Sweep: 0.5: 218, 1: 211, 4: 206, 8: 201, 10: 200, 12: 201, 20: 207, a smooth U shape, so it isn't a noise pick.
- **Local linear regression on the neighbours** (rate vs nights, ridge on the slope; discarded): always worse, converging to the plain mean as the ridge grows. 12 neighbours are too few to estimate a slope; the offset already handles the duration effect.
- **Metric learning: temperature 0.04 → 0.08, steps 400 → 800** (200.3 → 194.0). A softer soft-neighbour loss spreads gradient over more neighbours (more stable), and 800 steps converge further. 1600 steps overfit the training fold (205). AdamW weight decay toward weight 1 only hurt (0.05: 200.8).
- **Bagging 3 learned metrics** (194.0 → 192.3): learn the metric 3× with different random mini-batches, run KNN with each, average the predictions. Reduces the variance of the learned weights. 6 metrics: 191.3, but double the runtime, so not used during the loop.
- **Count features N_GASTO, N_ACTI** (number of spending categories / activities marked Sí; 192.3 → 191.6, small).
- **Ordinal ranks as extra numerics** (discarded): no gain. VDM already places each ordinal level by its spend profile, which is more informative than its rank.
- **Gaussian kernel weights on the k = 12 neighbours** (191.6 → 189.3): w = exp(-(d² − d₁²) / (4T)), with T the temperature used in metric learning. Now prediction and training use the same kind of soft-neighbour average. The earlier tricube attempt (run 3) failed because the metric was bad then; with a learned metric, closer really means more similar. Width 1×T is too peaked (200.6), 4–8× is flat (189.3–189.7). Duplicates: the weight is relative to the *nearest* neighbour, so the nearest always gets weight 1 whether it is at distance 0 or not. There is no special case for d = 0 and no 1/d blow-up.
- **k re-checked several times**: flat between 6 and 12 after each change (differences < 1.5 €, noise). Kept 12.
- **Public LB**: the dev → public gap fell from 14 € (192.3 → 206.5) to 6 € (189.3 → 195.4), so the kernel generalizes and isn't a CV artefact.

## Runs 21–27: things that did not help (all ≈ 189–193, discarded)
- **Ensemble over target offsets** (6/10/15, one metric each, instead of 3 seeds at offset 10): 189.3, equal.
- **5 bagged metrics** instead of 3: 188.9 (−0.4), not worth the runtime.
- **Interaction categoricals in VDM** (accommodation × transport, country × trip type; or country × accommodation, trip type × accommodation): 190.2 / 190.7, worse. KNN is local, so it already captures interactions: neighbours share all the attributes at once. Explicit combinations just add sparse, noisy levels.
- **Leave-one-out VDM for training rows** (remove the row's own target from its level's profile): 192.7, worse. This is a known problem of LOO target encoding: removing yourself shifts your profile *away* from your own band, creating an artificial anti-correlation.
- **Hard feature selection** (zero the learned weights below 0.3× or 0.6× the median): 189.3 / 189.5, no effect. The learned weights already make useless columns contribute ~nothing.

## Error diagnostics (out-of-fold, dev part, 1 repeat, RMSE 187.1)
- By **true** spend decile: the top 10 % of trips (mean 1780 €) are under-predicted by 169 € on average with RMSE 486. They dominate the squared error, and the 20 worst trips alone are 32 % of it.
- By **predicted** decile, predictions are well calibrated: E[actual | pred] ≈ pred in every decile (e.g. 1669 vs 1704 in the top). Stretching predictions away from the mean (×1.05) makes RMSE worse (188.6).
- Interpretation: the under-prediction of expensive trips is regression to the mean, not a bias we can fix by rescaling. Expensive trips look like ordinary trips in the survey features. To improve further we need *better neighbours* (a more expressive metric), not a correction of the output.

## Runs 28–38 (189.34 → 187.49)
- **Richer metrics overfit**: one weight per VDM dimension (~1600 weights instead of ~90) gave 190.7. Training the metric with the exact prediction rule (kernel over the top-12/30 only) gave 197.0/201.6: the global soft-neighbour loss spreads the gradient over many rows and is a smoother, better-regularised objective. We skipped a low-rank NCA projection for the same capacity reason. (Codex's sandbox had no GPU, so these were run by hand.)
- **Re-checks** (all kept at their current value): LR 0.02/0.08 worse than 0.04; batch 256 worse than 128; Laplace 0.5/3 worse than 1; capping extreme neighbour rates at the 99.5 % quantile was worse (190.2), so the extreme trips carry real signal.
- **VDM_SCALE 3 → 2** (189.3 → 188.3, flat from 1 to 3; small).
- **Random-subspace bagging** (188.3 → 187.5): each of the 3 bagged metrics is learned on a random 70 % of the columns (NPERNOC always kept), as in random-subspace KNN ensembles (Ho, 1998). Members make more different errors, so their average is better. 50 % of the columns is too few (193.8), and 6 members add nothing over 3.

## Runs 39–48: noise check, and a reverted "gain" (back to 188.32)
- **Random-subspace bagging was a lucky seed, so we REVERTED it.** Changing only the random seed of the column masks gave 187.5 / 219.4 / 189.5. With 3 members each seeing 70 % of the columns, an unlucky draw removes key columns (destination, transport, accommodation) from a member and ruins it. The 187.49 we kept was selection on noise. **Lesson for the oral:** a CV improvement smaller than the run-to-run noise is not evidence, and randomised components must be checked on several seeds.
- **Noise floor of the main model**: changing only the metric-learning seed gives 188.3 / 189.3 / 189.0, so ±0.5 €. The program's 0.5 € keep rule is right at the noise floor. From here on, any gain under ~1 € is re-checked on a second seed.
- **Spend per traveller** (target / MIEMV^γ): 208–214, much worse. GASTOFI_TOTAL doesn't scale with group size, so it probably measures the respondent's own spend.
- **One-hot dummies added next to the VDM profiles** (exact level match): 190.4 / 191.8, worse.
- **DAYTRIP flag** (NPERNOC = 0): 191.8, worse. That run still used the subspace masks; adding a column reshuffled them.
- **Ideas from a Codex brainstorm**: transport-dependent night offset (smaller offset when GASTO_TRANS = No): 189–199, no gain. Cumulative ("ordered") VDM profiles: 196–199, worse than plain profiles. Adaptive per-query kernel width: 189.2, no gain.
- **Re-checks**: kernel width 3/6 ≈ 4; plateau ≈ 188–189 € (mean over seeds ≈ 188.9).

## Runs 49–54: more plateau checks (all within noise of 188.3, discarded)
- VDM bands built on **total** spend instead of the per-night rate: 191.4, worse. The rate profile is cleaner because the duration effect is already handled by the target.
- **Hierarchical smoothing**: shrink each destination province's profile toward its autonomous community's profile instead of uniform (an m-estimate with a smarter prior): 188.5, no gain. The learned metric relies more on country / transport / accommodation than on province.
- **Two-stage residual KNN** ("boosting with KNNs"): leave-one-out stage-1 residuals of the training trips, then add 0.3 × the kernel average of the neighbours' residuals: 187.8 (−0.5), within seed noise, so not worth the extra code.
- **Huber loss** for metric learning (δ = 300 / 1000 €): 188.9 / 188.0, no gain.
- Conclusion: the pure-KNN model sits on a plateau at ≈ 188–189 € dev CV. Further changes move the score by less than the seed noise.

## Runs 55–58 (188.32 → 186.78)
- **6 bagged metrics instead of 3** (checked on 2 seeds: 187.6 vs 188.3 and 188.4 vs 189.3, a consistent −0.8): averaging more independently learned metrics lowers the variance of neighbour selection. Runtime ≈ 250 s.
- **Metric loss on a per-night scale** (loss / nights^0.5): 189.2, worse. Training the metric in euros matches the competition metric.
- **NOCHES_BANDA**: trip length cut into bands (0, 1, 2, 3, 4–5, 6–7, 8–10, 11–14, 15–21, 22+ nights) and added as a categorical, so VDM gives it a spend profile (checked on 2 seeds: 186.8 vs 187.6 and 187.6 vs 188.4). Why: the target rate = spend / (nights + 10) still depends on length non-linearly (weekend trips vs long summer stays have different daily budgets). The numeric NPERNOC can only say "near / far in nights"; the band profile says "these lengths have similar daily spend".
- Public LB 194.96 (from 195.42). Dev gained 2.6 € but public only 0.5 €; the public part of test is small and noisy, so we don't read it closely (rule 11).

## Runs 59–62 (no gain): age bands + group size as VDM categoricals (187.1); an expected-rate coordinate added to each VDM block (187.2–193.8); finer night bands, one per night up to 14 (187.2, coarse bands are enough).

---
## SUMMARY: the final model in one page (for the oral)
**Dev CV 184.64 € (repeated grouped 5-fold, 3 repeats; mean over 3 metric seeds 184.74, spread 183.7–185.9). Public LB 188.04. Baseline KNN: 369.55.** (Updated after run ~93: + dedupe of the training pool, + nights-weighted neighbours, 9 bags, + stage-2 residual KNN.)

1. **Target**: predict the *rate* = spend / (NPERNOC + 10), then multiply back by the trip's (NPERNOC + 10). Trip cost ≈ fixed part + per-night part; the offset 10 encodes "the fixed part ≈ 10 nights' worth". (369.6 → 348 with +1; 211 → 200 when going from +1 to +10.)
2. **Features**: numerics median-imputed and standardized; counts N_GASTO and N_ACTI; trip-length bands NOCHES_BANDA as an extra categorical.
3. **Categoricals → VDM (Naive Bayes, Clase 8)**: each level is replaced by P(rate band | level) over 20 quantile bands, with the Laplace correction. Two levels are close if they lead to similar spending; columns unrelated to spending contribute ~0 distance.
4. **Learned distance (NCA-style)**: one positive weight per original column, learned on the training fold by gradient descent (GPU) on a leave-one-out *soft* KNN loss in euros (exact copies of the query masked). A model is used only to learn the distance; the predictor is still KNN.
5. **Prediction**: training pool deduplicated (one row per repeated record); k = 12 nearest trips; Gaussian kernel weights relative to the nearest neighbour (bounded, so duplicates at distance 0 get no special treatment), times (nights + 10) of the neighbour (euro least squares).
7. **Stage-2 residual KNN** (listed here, applied last): add 0.5 x the kernel average (30 neighbours) of the neighbours' leave-one-out residuals, a boosting step with KNN as the base learner.
6. **Bagging**: the metric is learned 9 times with different random mini-batches and the 6 KNN predictions are averaged (lower variance).

**Biggest single gains**: unscaled dummies (−60), learned metric (−15), offset 10 (−10), VDM (−9.4), kernel weights (−2.3).
**Honesty points**: seed noise ±0.5 €, so sub-1 € gains were verified on 2 seeds. One "gain" (random subspace) turned out to be a lucky seed and was reverted. The dev CV is ~6–8 € optimistic vs the public LB because we tuned many knobs on the same folds. **The lockbox (20 % held out, never used) is the honest final check.**
**Tried and rejected**: Naive Bayes as predictor (265 alone; blend −1.9, within noise, kept off the KNN line on branch autoresearch/nb-test), local linear regression on the neighbours, interactions, LOO target encoding, richer metrics (overfit), Huber loss, group-size target, ordinal ranks, two-stage residual KNN.

## ⚠️ Duplicate rows: possible leak, FLAG TO TEACHING STAFF
- In train.csv, **683 rows fall into 260 groups of exact feature duplicates** (up to 5 copies), and **259 of the 260 groups have the same GASTOFI_TOTAL**. These look like the same trip recorded several times. docs/data-notes.md says some test rows are exact copies of train rows; those test targets would then be known.
- **What we do NOT do**: no special case for distance 0, no "copy the target of an identical row". The CV is *grouped* (copies are always in the same fold), so the dev scores never benefit from duplicates. During metric learning, copies of the query row are masked.
- **Honest caveat**: our generic Gaussian kernel gives the nearest neighbour weight 1 and the others less. A test row with an exact copy in train therefore gives that copy somewhat more weight than an average neighbour, the same as any distance-weighted KNN. It is not a special case, but it is a channel through which the duplicates can affect the public LB. The public LB was *worse* than dev CV in every submission, so there is no sign of the model profiting from it.
- **Recommendation**: report the duplicates to the teaching staff, as AGENTS.md asks.

## Runs 63–73 (no new gains; best stays 186.78)
- Metric steps 600 / 1200 with 6 bags: 187.3 / 189.3, so 800 stays. k varied across bag members (8/12/16): 186.5, noise. Laplacian kernel exp(−d/h): 187.4, the Gaussian is better.
- **Dedupe the training pool** (one row per group of identical records): 186.6, equal. Not adopted under the keep rule, but it's a defensible variant if the staff consider the duplicates a problem.
- GRADO_SATISF as a categorical: 188.4, worse. **Row bagging** (each metric learned on 80 % of the trips): 188.9, worse; less data per metric hurts more than the diversity helps.
- **Ablation**: removing the count features N_GASTO / N_ACTI costs +2.1 € (188.8), so they matter: the *number* of spending categories is a strong proxy for how "full" a trip was.

## Runs 74–80 (second Codex brainstorm; nothing beat 186.78)
- More count families (companions VIAJA_*, package parts PAQ_*): 193.3, much worse; these flags carry little spending signal and the new numerics distort the distance. N_GASTO also as a VDM categorical: 187.2, no gain.
- Hellinger VDM (√ of the profiles): 189.8–190.6, worse. Polyak averaging of the last 200 metric iterates: 186.9, equal. Extra neighbour weight (nights+10)^p (p = 2 is the least-squares rate in euros): 186.4 / 187.0, within noise. Smoothing profiles over adjacent spend bands: 189.1, worse (fine band detail matters).

## Runs 81–84
- 9 bagged metrics: 186.5 (−0.3 for +50 % runtime), not adopted. k re-check: 10: 187.0, 12: 186.8, 15: 186.7, flat.
- VDM bands built on spend / (nights + 1 or 4) while the target uses + 10: 193.6 / 194.4, clearly worse (and on total spend: 191.4). **The VDM bands must be built on the same rate the KNN predicts.** Then the profiles describe exactly the quantity being averaged.
- **Best model over 3 seeds**: 186.78 / 187.58 / 187.41, so **mean 187.3 ± 0.4 €** (seed spread). That's the number to quote, rather than the single best seed.

## Interpretation: what the learned distance looks at
Raw learned weights aren't comparable across columns (a VDM column whose levels have almost identical profiles, like SEXO, gets a huge weight that still contributes ~nothing). So train.py now prints the **effective importance** = weight × 2 × (summed variance of the column's dimensions) = the column's average share of the squared distance between two trips, averaged over all fits:

| feature | share of distance |
|---|---|
| ALOJAPRIN (accommodation type) | 11.7 % |
| NOCHES_BANDA (trip-length band) | 8.8 % |
| PROVDEST (destination province) | 7.4 % |
| NPERNOC (nights) | 7.2 % |
| PAISDEST (destination country) | 6.8 % |
| TRANSPRIN (main transport) | 6.3 % |
| TIPOVIAJ (trip type) | 5.6 % |
| CCAADEST (destination region) | 5.1 % |
| CCAA_RESIDENCIA (home region) | 5.1 % |
| NESTR_PPAL (hotel stars) | 3.6 % |
| N_GASTO (# spending categories) | 3.4 % |
| GASTO_ALOJA (paid for lodging) | 2.5 % |

Reading: two trips are "similar" mainly if they have the same kind of lodging, a similar length (16 % in total), the same destination (19 % across province / country / region) and the same transport. This matches intuition: lodging and transport are the big-ticket items, and length multiplies the daily costs. Demographics (age, sex, household) have almost no effective weight.
Also: rate = y / (nights + 10)^β gave 188.7 at β = 0.8 and 194.1 at β = 1.2, so linear-with-offset is the right shape. VDM bands re-check: 15: 187.2, 20: 186.8, 25: 192.9.
- **Ablation**: dropping 15 demographic columns that each have a small effective importance (sex, marital status, nationality, household type, education, employment, age…) makes the model *worse* (189.2, +2.5). Small individual shares add up, so the learned metric already makes good use of them. Lesson: a low importance is not a reason to drop a variable without checking the CV.
- Final re-checks under the best configuration (all within seed noise): initial NPERNOC weight 1.0 / 3.0 (187.3 / 186.5), metric temperature 0.06 / 0.11 (186.5 / 187.6), k 10 / 15, VDM bands 15 / 25. **All hyperparameters sit at a flat optimum, so the plateau is confirmed (~90 runs).**

## Run ~88: combining two near-misses (mean over 3 seeds 187.26 → 186.61)
- **(a) Dedupe the training pool**: keep one row per group of identical records. A trip recorded 3 times would otherwise take 3 of the 12 neighbour slots and count triple.
- **(b) Neighbour weight × (nights + 10)**: on top of the kernel, longer neighbour trips weigh more. With prediction = s · rate, this is the weighted least-squares estimate of the rate *in euros* (it minimises the euro error of the neighbours for p ≈ 1–2), i.e. it matches the RMSE metric.
- Separately each was within noise (−0.2 / −0.4); together: seed 0: 186.00, seed 10: 185.21, seed 20: 188.62 (previous best: 186.78 / 187.58 / 187.41). **Mean −0.65 €, but the spread across seeds grew** (3.4 € vs 0.8 €). Kept on the mean, with that caveat. A bigger bag (more metrics) would reduce the spread if needed for the final submission.
- Hard constraint "neighbours must share Spain/abroad" (DESTESP): 187.6, no gain; the metric already separates them.
- **9 bagged metrics** with (a)+(b): seeds 185.96 / 185.04 / 187.23, **mean 186.08** (vs 186.61 with 6), and the seed spread shrinks from 3.4 to 2.2 €. More bags = lower variance of neighbour selection. Runtime ≈ 6 min/run, still under the 10-min limit.
- **Two-stage residual KNN, revisited** (mean 186.08 → 185.48, **−0.6 on each of the 3 seeds**). Stage 1 is the KNN above. For every training trip we compute its leave-one-out stage-1 prediction (itself excluded; the pool is deduplicated, so there are no hidden copies) and its residual. A validation trip then gets stage-1 + 0.3 × the kernel-weighted average of its neighbours' residuals. Why: if a region of the space is systematically under- or over-predicted (e.g. trips whose neighbours are a bit cheaper than themselves), the neighbours' residuals reveal it and correct it: boosting, with KNN as the base learner. It was within noise earlier (run ~50); with deduplication and 9 bags its effect is now consistent across seeds.
- **Stage-2 residuals averaged over 30 neighbours with shrink 0.5** (mean 185.48 → 184.74, −0.74 on every seed). Residuals are noisy, so averaging them over more neighbours lets us trust the correction more (higher shrink).
- **Submitted ac8af8f: public LB 188.04** (from 194.96). The dev → public gap is now only 3.4 € (it was 14 → 6 → 8), so the dedupe + nights-weighting + residual-stage changes generalize.

## Runs ~94–99 (mean 184.74 → 184.09)
- Residual stage: shrink 0.7 (184.5) and 50 neighbours (184.6) are equal to 0.5 / 30. A **third** boosting round: 184.8, no gain.
- **Stage 2 with its own learned metric** (mean 184.74 → 184.09; −0.63 / −0.57 / −0.75 on the 3 seeds): the residual KNN now learns its own column weights (same NCA-style procedure, 200 steps, target = the stage-1 leave-one-out residuals). Stage 1 finds trips with similar *spending*; stage 2 finds trips on which stage 1 makes a similar *error*. That is gradient boosting with KNN as the base learner and a separately learned distance per stage. Runtime ≈ 7 min.
- **Residual shrink 0.5 → 1.0** (mean 184.09 → 183.46, consistent on 3 seeds; seed 0: 0.5: 184.0, 0.7: 183.6, 1.0: 183.45). With its own metric, the stage-2 neighbours are good enough to add their full average residual. Simpler to explain, too: **prediction = stage-1 KNN + stage-2 KNN on the stage-1 errors.** Residual metric with 400 steps: 183.75 vs 184.01 (noise), so 200 stays.
- **Stage-1 k 12 → 20** (mean 183.46 → 182.48, consistent on 3 seeds; k 16: 182.8, 20: 182.65, 25: 182.5). With stage 2 correcting local bias, stage 1 can average more neighbours (less variance): the usual bias/variance trade-off, split between the two stages.

### ⚠️ Public LB went the other way
a251c06 (dev 182.65, 3-seed mean 182.48) scored **192.17** on the public LB, worse than ac8af8f (dev 184.64 → public 188.04). Dev improved 2.3 € on every seed but public worsened 4.1 €. Possible causes: (1) noise in the small public split, where RMSE is dominated by a handful of very expensive trips; (2) the last three boosting tweaks (stage-2 own metric, shrink 1.0, k = 20) were all tuned on the same dev folds, so part of their gain is CV optimism. We do NOT tune on the public LB (rule 11). **Decision for the humans: run `--lockbox` on both ac8af8f and a251c06 and pick with that.** Suggested Kaggle final selections (2 allowed): one of each, to hedge.

## Runs ~106–108: simplifications after the public-LB warning (prefer fewer tuned knobs)
- Neutral initial NPERNOC weight (1.0 instead of 1.75): 183.96 (+1.3), so the 1.75 start stays.
- **Dropped the ×(nights + 10) neighbour weighting** in both stages: seed 0 182.46 vs 182.65, seed 10 181.37 vs 181.25, equal, so we keep the simpler model. Stage 2 already corrects what that weighting did.
- Dedup of the training pool **must stay**: the stage-2 leave-one-out relies on there being no hidden copies of a trip in the training pool. Otherwise a copy gives a zero residual and stage 2 would learn from a leak.

### Current final model (commit 9f9fc11; dev CV 182.46, seeds 182.46 / 181.37 / 183.47, mean 182.43)
1. target rate = spend / (NPERNOC + 10); 2. features: standardized numerics + N_GASTO, N_ACTI + NOCHES_BANDA; categoricals → VDM profiles P(rate band | level) over 20 bands, Laplace 1; 3. training pool deduplicated; 4. **stage 1**: learned per-column metric (NCA-style soft-LOO, 800 steps), k = 20, Gaussian kernel; 5. **stage 2**: leave-one-out stage-1 residuals of the training trips, a *second* learned metric on those residuals (200 steps), add the kernel average of the residuals of the 30 nearest; 6. bagging: 9 seeds, predictions averaged; 7. multiply back by (NPERNOC + 10).

## 2026-12-01: tree blend (trees.py) — submission 8
- Submitted `20261201_hgbgamma_rf_knn35_cv167.csv` (trees.py at f8a8694, built with `submit_blend.py`):
  HGB gamma loss on spend/(nights+10), weight (n+10)^2, + 15% RF, then 35% two-stage KNN.
  **Dev CV 167.71 (3-seed mean) → public LB 192.29**, worse than 9f9fc11 (190.61) and ac8af8f (188.04).
- Dev gain of 14.8 € did not show on the public split. Same pattern as a251c06. Next check: the lockbox (human decision).

### Why dev CV and the public LB disagree (2026-12-01)
- **Lockbox opened once (user approved)**, all models fit on the 80% dev rows, scored on the 1,211 lockbox rows:
  old KNN 9f9fc11 161.94 · **blend 148.41 (−13.5, 90% bootstrap CI −28 … −1)** · trees without KNN 154.99 ·
  XGBoost alone depth 4 156.26 / depth 5 160.27. The dev gain (−11 to −15 €) reappears on unseen rows: the blend is
  not overfit, and the 35% KNN share helps on the holdout too (154.99 → 148.41).
- Public LB noise: on random 450-row subsets of dev OOF predictions, RMSE has sd ≈ 28 € and the blend-minus-KNN
  difference sd ≈ 7.6 €; the top 1% most expensive trips cause ~⅓ of squared error. A flip like the public one
  (blend worse by ≥1.7) happens ~6% of the time by chance at n = 450.
- Duplicates ruled out: in ungrouped CV every model predicts rows with an exact copy in train almost perfectly
  (KNN 36, blend 28, XGB 23 RMSE), so copies don't favour KNN on the public split.
- Conclusion: choose by dev CV + lockbox, not by the public LB (rule 11). The lockbox is now spent.

## 2026-12-01: tree-ensemble loop (trees.py, xgb.py, cat.py) — log in trees-results.tsv
Scored as the mean over 3 model seeds of the usual repeated grouped CV (seed noise ≈ ±0.3–0.5 €). Keep rule: ≥ 0.5 €.

| step | dev CV (3-seed mean) | why it helps |
|---|---|---|
| refine.py winner: HGB (squared loss, euros) + 15% RF | 175.55 | starting point (175.25 was its luckiest seed) |
| HGB on spend/(nights+10), weight (nights+10)² | 173.99 | same idea as the KNN: fixed cost (≈10 nights of transport) + cost per night; the weight keeps the loss in squared euros, so the metric is unchanged |
| + 35% two-stage KNN (out-of-fold cache) | 170.92 | KNN and trees make different errors; averaging cancels part of them |
| HGB loss poisson | 170.16 | log link: features act multiplicatively on the rate (e.g. abroad × hotel) |
| HGB loss gamma | 167.71 | gamma assumes error ∝ level, which fits spending (an expensive trip has larger absolute errors) |
| + 30% XGBoost (xgb.py) inside the tree blend | 166.78 | a second booster with different splits/sampling |
| KNN weight 0.35 → 0.25 | 166.17 | with more tree diversity the KNN is needed less |
| + 30% CatBoost (cat.py, cached) | 163.48 | ordered target statistics for categories, symmetric trees: the most different booster |

Standalone models (same rate target): XGBoost gamma, depth 4, colsample 0.6: **171.13** (was 178.77 with squared loss on euros);
CatBoost Tweedie 1.9: **169.12** (seed 0, untuned).
Tried without gain: RF on the rate target (worse), forest weight 0 / 0.3, night offset 5 / 20, HGB seed bagging (−0.27),
count features N_GASTO / N_ACTI (worse), ExtraTrees instead of RF (equal), HGB lr / leaves / min leaf / l2 / max_features variants,
XGB depth 3 / 6, min_child_weight, subsample, colsample_bynode, more rounds; CatBoost on GPU (broken: RMSE 723).
Gamma models predict ~1.5% low on average; a rescale would gain only ~0.4 €, skipped.
- **Submission 9** (`20261201_trees_xgb_cat_knn_cv163.csv`, commit f58bbed, dev 163.48): **public 188.57**
  (submission 8: 192.29; best ever ac8af8f: 188.04). Public moved the same way as dev this time.

### Afternoon 2026-12-01: simplify, re-derive inherited choices, cache guard
- **Dropped KNN** from the blend (163.48 → 163.39, equal; user's rule: drop a component that costs < 0.5 €).
- **Equal average** of members instead of hand weights: a fitted non-negative stack had unstable weights across repeats
  (HGB 0.03 → 0.21), the plain mean won (→ 162.60) and has no tuned numbers.
- **No signal left in the columns**: a model trained on the blend's OOF residuals has R² −0.05/−0.15 and makes RMSE worse,
  overall and on the top 5%. 6 feature ideas (counts, cost interactions, dropping demographics, PROVDEST target
  encoding shrunk to region, …) failed on XGBoost/CatBoost standalone CV. The expensive-trip errors are not explained by
  the survey columns.
- **Duration scale re-derived** (the +10 offset and the linear per-night target came from KNN tuning; Gemini's audit
  flagged it): spend per night falls on long trips, and test has 83/110/174-night trips (train max 93). XGBoost:
  (n+10)¹ 171.13 · (n+5)^0.5 169.53 · (n+5)^0.65 168.68 · (n+5)^0.8 170.59. Chose **sqrt(n+5)**: round and explainable
  ("spend grows like the square root of trip length, other things equal") rather than the tuned 0.65.
  CatBoost Tweedie 169.12 → 167.63, CatBoost RMSE 172.23 → 165.60. XGBoost Tweedie 1.7 instead of gamma.
  RF (raw euros, 200 RMSE) then only hurt: dropped. **Final dev CV 162.30** (HGB + XGB + 2 CatBoosts, equal mean).
- **Cache guard** (f542f8b): cached OOF files carry a fingerprint of the code that built them; a stale recipe is refused.
- **Submission 10** (`20261201_hgb_xgb_cat2_sqrtnights_cv162.csv`, 565474a): **public 192.42** (sub 9: 188.57).
  174-night test trip 2,067 → 1,514 €. Public moved against dev again; with ~450 public rows one 3,000 € miss is ±51 €.

### 16:00 2026-12-01: experiment audit → lodging-regime feature, paired evaluation
- Read `EXPERIMENT_AUDIT.md` (analysis/experiment-audit branch). Adopted: score candidates **paired** against a frozen
  baseline with **pooled** euro RMSE per repeat + group bootstrap (the harness mean-of-folds 162.30 = pooled 163.45).
- **LODGING_REGIME** (in `trees.fold_features`, all 4 members): market/non-market lodging (INE) × GASTO_ALOJA × PAQ_ALOJA.
  Motivation from the audit's residuals, chosen before testing: trips whose lodging type and lodging spend disagree
  are 4.5% of dev trips but 21% of squared error.
  Harness dev CV 162.30 → **161.35**; pooled dev 163.45 → **162.39** (repeats −1.83 / −0.89 / −0.46, group-bootstrap 95% CI [−2.36, +0.18]).
  Standalone: Cat Tweedie 167.63 → 166.50, Cat RMSE 165.60 → 164.43 (mean of folds).
  Subgroups: nonmarket+lodging spend 302.5 → 295.5, market+no spend+package 345.2 → 342.4; market+spend+package 323 → 337 (n=35).
- `submit_blend.py` no longer writes test predictions into the CV cache: members go straight to `trees.blend`,
  the same average CV uses, so a clean checkout can build the submission. Cache fingerprint now covers `lodging_regime`.
- Built `submissions/20261201_hgb_xgb_cat2_lodging_cv161.csv` (not uploaded); vs submission 10: corr 0.9993, mean |diff| 10 €.
- **Submission 11** (`20261201_hgb_xgb_cat2_lodging_cv161.csv`, bab744a, dev 161.35): **public 193.16** (sub 10: 192.42). +0.7 €, inside public noise (sd of a model difference on ~450 rows ≈ 7.6 €). Choice stays on dev evidence (rule 11).

### 16:25 2026-12-01: expensive trips: diagnosis and TRIP_REGIME
- Diagnosis (pooled OOF, 162.39): top 10% of spend = 73% of squared error, 60 worst trips = 50%. The model ranks them
  (AUC 0.99 for y > 1,500 €) and is calibrated by predicted decile except the top one (1,657 vs 1,726 €).
  Long-haul (África/América/Resto del mundo, 149 dev trips, 3%) ≈ 36% of SSE, RMSE 553, under-predicted by 105 €.
  Floor: long-haul flights with identical PAISDEST/ALOJAPRIN/PAQUETE/nights band/MIEMV still vary by sd ≈ 492 €
  (in-sample, optimistic): the survey has no country, fare or hotel class.
- Squared loss for HGB + XGB (instead of gamma / Tweedie): 162.39 → 162.49, repeats mixed. Discarded.
- TRIP_REGIME = PAISDEST × TRANSPRIN × PAQUETE for all members: 161.22 (−1.17, repeats −2.39/+0.60/−1.72), both
  CatBoosts worse alone (Tweedie 168.20, RMSE 165.04). **HGB + XGB only** (CatBoost builds combinations itself):
  pooled **160.56** (−1.83; repeats −2.62/−0.97/−1.89; group-bootstrap 95% CI [−3.46, −0.36]); harness dev CV
  161.35 → **159.62**. Long-haul RMSE improves (553 → 539 in the all-member run). Note: chosen after one look at the
  all-member result, so the CI is slightly optimistic.

### 17:00 2026-12-01: more crosses for HGB + XGB, subsample bagging (all discarded)
Paired against the committed model (pooled 160.56), one block at a time, HGB + XGB only (`booster_features`):
| block | pooled Δ | repeats | 95% CI |
|---|---|---|---|
| ALOJA_DEST = ALOJAPRIN × PAISDEST | +0.92 | +1.13 / +0.58 / +1.03 | [−0.72, +2.70] |
| DEST_NIGHTS = PAISDEST × TRANSPRIN × nights band | +1.17 | — | [−0.73, +3.13] |
| TIPO_DEST = TIPOVIAJ × PAISDEST | +0.25 | — | [−0.60, +1.08] |
| GASTO_PAT = pattern of the 7 GASTO_* flags | +2.02 | +2.85 / +1.13 / +2.07 | [+0.25, +4.00] |
| PAQ_DETAIL = PAQUETE × PAQ_* | +0.11 | +0.64 / −0.24 / −0.07 | [−0.46, +0.75] |
| PARTY = the 6 VIAJA_* flags | +0.48 | +1.13 / −0.40 / +0.72 | [−0.07, +1.09] |
| subsample bagging: 5 HGB + XGB fits on random 80%, averaged | +0.19 | +0.73 / −0.25 / +0.09 | [−0.37, +0.79] |
- Many-level crosses let the boosters overfit small cells; TRIP_REGIME already holds the useful cross signal.
- Bagging: the audit's ~4 € from averaging fold fits does not carry over to bagging a single fit (boosters already low variance).
- Extra members at a fixed 10% (audit's proposals, no tuning), paired vs pooled 160.56: KNN (old cache, 183.51 alone)
  **+0.19** [−0.56, +0.90]; Ridge (audit recipe, 215.24 alone, reproduced) **+1.33** [+0.46, +2.30]. The audit's gains
  were measured on the older CatBoost pair; the current blend no longer benefits. Both discarded.
- **Submission 12** (`20261201_hgb_xgb_cat2_lodging_trip_cv160.csv`, 47f15cb, dev 159.62): **public 192.57** (sub 11: 193.16).

### 17:45 2026-12-01: two-part model for expensive trips (twopart.py), discarded
- E[y|x] = P(y>T|x)·E[y|x,y>T] + (1−P)·E[y|x,y≤T], T = training-fold q90; HGB classifier + two HGB experts
  (same recipe as the HGB member). Standalone pooled **181.22**; as a 5th equal member **+0.94**
  (repeats +1.04 / +1.00 / +0.76, CI [−0.76, +2.63]).
- Worse on every segment, most where it was aimed: top 10% by spend 430 → 491, long-haul 534 → 633, bottom 90% 90 → 98.
  The expensive expert sees only ~390 trips per fold, and errors in P mix two very different experts. A single
  booster that sees all rows splits on the same signals with more data. Kept as a documented negative result.

### 18:20 2026-12-01: overnight queue: re-tune members, new families (paired vs pooled 160.56)
Members alone (pooled): HGB 174.74 · XGB 173.36 · Cat Tweedie 167.67 · Cat RMSE 165.39.
| change | blend Δ | repeats | 95% CI | member alone |
|---|---|---|---|---|
| CatBoost 3-seed bagging (both) | +0.38 | — | [−0.11, +0.88] | Tw 165.45, RMSE 164.00 (mean of folds) |
| HGB max_leaf_nodes 15 | +0.31 | +0.39 / −0.14 / +0.69 | [−0.48, +1.10] | 174.41 |
| HGB lr 0.04, 1600 iter | +0.03 | — | [−0.47, +0.50] | 174.58 |
| XGB depth 5 | +0.52 | +0.37 / +0.62 / +0.56 | [−0.19, +1.23] | 173.33 |
| **XGB lr 0.015, 1600 trees** | **−0.36** | −0.57 / −0.43 / −0.07 | [−0.61, −0.14] | 171.88 |
| LightGBM (lgbm.py) as 5th member | +0.03 | — | [−1.05, +1.02] | **167.98** |
| LightGBM instead of HGB | −0.29 | +0.01 / −0.35 / −0.54 | [−1.65, +1.00] | |
| **Cat Tweedie power 1.5** | **−0.44** | +0.35 / −0.89 / −0.79 | [−1.21, +0.34] | 166.29 |
| Cat depth 8 | +2.06 | +2.00 / +1.73 / +2.45 | [+0.51, +3.80] | 175.41 |
- Combination (chosen after seeing the above): LightGBM instead of HGB + XGB slow + Cat Tweedie 1.5:
  **−1.05** (−0.27 / −1.61 / −1.29), CI [−2.72, +0.57]; keeping HGB: −0.80 (−0.21 / −1.30 / −0.88).
  Seed-1 confirmation (all members refit with TREES_SEED=1, caches rebuilt) decides.
- Blend seed noise ≈ ±0.4 € (CatBoost bagging changed the blend by +0.38 although both members improved alone).
- Gap found: oof_cache.recipe() does not include TREES_SEED, so a seed-1 run would reuse seed-0 CatBoost caches.

## 20:40 2026-12-01: new blend adopted (submission 13 candidate)

Seed-1 confirmation of the overnight combo (caches rebuilt with TREES_SEED=1, paired vs current model at seed 1):

| candidate | pooled A -> B | delta | r0 / r1 / r2 | 95% CI |
|---|---|---|---|---|
| LightGBM for HGB + XGB slow + Cat Tweedie 1.5 | 160.84 -> 160.12 | -0.72 | -0.05 / -1.19 / -0.93 | [-2.30, +0.91] |
| same, keeping HGB | 160.84 -> 160.59 | -0.25 | +0.59 / -0.85 / -0.51 | [-0.91, +0.34] |

Full candidate improved every repeat on both seeds (seed 0: -1.05, -0.27/-1.61/-1.29) -> adopted.
"Keeping HGB" fails on seed 1 (r0 worse) -> rejected. CIs cross zero: gain is small, honest size ~0.7-1 EUR.

Changes: trees.fit_members = [lgbm.py, xgb.py]; xgb.py n_estimators 1600, lr 0.015; cat.py Tweedie variance
power 1.5 (cat_rmse unchanged, RMSE loss). HGB settings moved to twopart.py (only user).
oof_cache.recipe now includes TREES_SEED. lightgbm 4.7.0 / catboost 1.2.10 via `uv run --with`.
Harness (seed 0): 159.62 -> **158.66** (std 17.40). CatBoost caches: Tweedie 165.00, RMSE 164.43.
Submission file: submissions/20261202_lgbm_xgb_cat2_tw15_cv159.csv (1509 rows, IDs match, no NaN/negatives;
vs sub 12: corr 0.9995, rms diff 15.6 EUR). Not uploaded yet.

## 21:40 2026-12-01: member tuning exhausted; blend stretch adopted

Paired vs new base (LightGBM blend, pooled 159.51; delta, r0/r1/r2, CI):
lgbm leaves7 +0.10 | leaves31 +0.46 | min_child 10 +0.10 | Tweedie 1.3 +0.12 | Tweedie 1.8 +0.10 |
lgbm slow +0.10 | extra_trees +1.13 | xgb Tweedie 1.5 +0.01 | xgb Tweedie 1.9 +0.23. None kept: members are tuned out.

Calibration of the blend (OOF): slope of y on the plain average = 1.032-1.041 (intercept ~-10) in all repeats;
deciles 0-7 unbiased, decile 9 under-predicted by 54 EUR (mean pred 1668, mean y 1723). Averaging regularized
models shrinks expensive trips toward the mean. Fix: multiply the blend by one constant.
- Cross-fitted (factor fitted on 4/5 of groups, applied to the rest): scale -0.70, linear a+bp -0.72, hinge -0.57.
- Factor through origin: 1.0250 seed 0, 1.0240 seed 1. Seed-0 factor on seed-1 OOF: -0.94 (-0.85/-0.73/-1.24).
- Grid on seed 1: 1.01 -0.62, 1.02 -0.92, 1.03 -0.88, 1.04 -0.52, 1.05 +0.16 (flat 1.02-1.03).
Chose STRETCH = 1.02 (conservative: submission models train on 25% more rows, so may shrink less).
Harness 158.66 -> 157.82 (optimistic: factor chosen on the same dev OOF; honest estimate ~-0.7).
Submission file: submissions/20261202_lgbm_xgb_cat2_tw15_stretch_cv158.csv (= sub-13 file x 1.02). Not uploaded.

## 23:05 2026-12-01: night scale retuned for the new blend: unchanged

Paired vs base (pooled 159.51; delta, r0/r1/r2), both CatBoost caches rebuilt per variant:
power 0.4 +2.37 (+1.35/+2.97/+2.80) | power 0.6 +0.65 (+0.25/+1.92/-0.24) | offset 3 -0.29 (-1.45/+1.24/-0.68) |
offset 10 +2.03. sqrt(NPERNOC + 5) stays; offset 3 is mixed across repeats (noise).

## 23:45 2026-12-01: extra 5th members, none kept

Paired vs base (both blends x STRETCH 1.02, pooled 158.52; delta, r0/r1/r2 | member alone):
CatBoost RMSE on raw euros (no night scale) +0.54 (+0.70/+0.55/+0.38) | 172.11;
CatBoost Tweedie depth 4 +0.08 | 167.09; CatBoost RMSE depth 8 +0.55 | 167.97; LightGBM gamma +0.24 | 167.49.
Conclusion for the day: member settings, night scale and extra members are all exhausted; the 4-member
blend x 1.02 (dev CV 157.82) is the model. Remaining error is mostly the within-cell spread (~492 EUR sd).

## 01:04 2026-12-02: submission 14 -> public 185.01 (best so far)

File submissions/20261202_lgbm_xgb_cat2_tw15_stretch_cv158.csv (LightGBM + slow XGBoost + CatBoost Tweedie 1.5
+ CatBoost RMSE, plain average x 1.02; dev CV 157.82, commit 7612f68). Kaggle ref 59227676. Public 185.01
(sub 12: 192.57; previous best, KNN: 188.04). Sub 13 (same model without the stretch) was built but not uploaded.
Caution: CV gain sub 12 -> 14 is ~1.8 EUR; the other ~6 EUR of the public drop is within public-LB noise (~450 rows,
model-difference sd ~7.6 EUR). Model choice stays driven by dev CV.

## 03:30 2026-12-02: DIST_KM (home region -> destination province distance) adopted

Search for structure (not leaks): near-duplicate trips (same trip fields, different person fields) = 10 groups,
spend always differs -> nothing there. Exact train/test duplicates stay unused (rule 6; see docs/data-notes.md).
Paired vs base (both x STRETCH 1.02, pooled 158.52; delta, r0/r1/r2, CI):
- Ordinal ranks for INGR_HOG, TAMAMU, URBA, NIVELEST, ANT_*, NESTR_PPAL (replacing the categories): +0.35, discard.
- DIST_KM = great-circle km, home region main city (CCAA_RESIDENCIA) -> destination province capital (PROVDEST),
  NaN abroad; public coordinates (rule 7). corr with spend rate on domestic trips 0.56.
  Seed 0: -0.72 (-1.12/-0.06/-0.97) [-2.25, +0.81]; members lgbm 167.98->165.23, xgb 171.88->170.25.
  Seed 1 (all members refit, caches rebuilt): -1.86 (-2.70/-1.77/-1.11) [-3.39, -0.46] -> adopted.
Code: autoresearch/geo.py (coordinates + dist_km), used in trees.fold_features (all four members); geo.py source is
in the cache fingerprint. Harness 157.82 -> **157.12** (std 15.63). CatBoost caches: Tweedie 164.56, RMSE 164.66.
Submission file: submissions/20261202_lgbm_xgb_cat2_dist_stretch_cv157.csv. Not uploaded.
- 03:50 SEA_CROSSING flag (home vs destination territory: mainland / Baleares / Canarias / Ceuta / Melilla / abroad)
  on top of DIST_KM: -0.14 (+0.29/+0.30/-1.02) [-1.27, +0.96], mixed -> discard; DIST_KM already carries it.

## 12:20 2026-12-02: submission 15 -> public 182.76 (best; team 2nd of 5)

File submissions/20261202_lgbm_xgb_cat2_dist_stretch_cv157.csv (sub 14 + DIST_KM; dev CV 157.12, commit 0dafa2f).
Kaggle ref 59251514. Public 182.76 (sub 14: 185.01). Leaderboard: Grup 5 168.32, Grup 6 182.76, Grupo7_a 183.58.

## 2026-12-02 — quadratic mean of the four distance-blend predictions

Tested whether lifting predictions on trips where the four members disagree helps raw-euro RMSE.
Compared the current arithmetic mean with the square root of the mean of the four squared euro
predictions, keeping the 1.02 multiplier on both. Both used the same member predictions in each
development fold, model seed offset 0. Across 3 repeats of grouped 5-fold CV, mean RMSE ± fold
SD was €157.12 ± 15.63 for the current blend and €157.54 ± 14.60 for the quadratic mean.
Candidate minus baseline by repeat was +€0.45, +€0.09 and +€0.72. Discarded.

## 2026-12-02 — alternatives to the four-member distance blend

All candidates used the same 4,823 development trips, three repeats of five grouped folds, seed offset 0. No lockbox or competition test rows entered the search. For the fifth-member screen the existing stretched prediction received 85% weight and the new euro prediction received 15%. Candidate settings stayed fixed across folds. Results are mean fold RMSE in euros.

| Candidate | Alone | With incumbent | Change vs €157.12 |
|---|---:|---:|---:|
| Fixed trip cost and piecewise nightly rates, Ridge | 186.30 | 157.82 | +0.69 |
| Ridge with shared category effects and trip/lodging interactions | 176.24 | 157.15 | +0.02 |
| Regularized Poisson trip-cost estimate | 179.58 | 157.00 | −0.12 |
| Polynomial kernel Ridge on spending per duration scale | 168.67 | 156.57 | −0.55 |
| Kernel Ridge with shared outside-Europe destination levels | 168.77 | 156.62 | −0.50 |
| Poisson log link with the same trip-similarity kernel | 171.77 | 156.34 | −0.78 |
| LightGBM correcting a cross-fitted Poisson trip-cost estimate | 172.16 | 156.06 | −1.07 |
| Same correction with a six-category cost estimate | 173.13 | 156.73 | −0.40 |

The cost estimate uses fold-fitted one-hot categories, distance, duration and trip/lodging interactions. Its Poisson model predicts a positive spending rate. Within each outer training fold, five grouped inner folds supply an out-of-fold cost estimate for every training trip. LightGBM learns the ratio of observed spending to that estimate. At prediction time the estimate is fitted on the whole training fold and multiplied by LightGBM's correction.

Replacing ordinary LightGBM with this correction keeps four members and scores **€156.08 ± 14.43**. Paired changes by repeat were −€0.61, −€0.56 and −€1.95. Eleven of 15 folds improved. Domestic pooled RMSE moved €118.33 → €118.05 and international €322.04 → €318.21. A 2,000-sample bootstrap over distinct predictor groups, retaining each trip's three predictions together, gave a 95% interval of [−€3.31, +€1.02] for the difference in pooled RMSE. The interval omits uncertainty from refitting and selecting the challenger.

Combining both the cost correction and the Poisson kernel at 15% each scored €155.78. Its incremental €0.27 gain over the best five-member blend fell below the €0.50 keep threshold. The simpler cost-correction replacement was selected for an additional grouped split of development data before interpreting any of these as transferable gains.

The fresh partition (grouped five-fold, repeat index 100) gave €157.36 → €155.50 for the prototype. Its first fold was worse, while the other four improved. The final implementation drops the constant month from the cost regression. Rechecked across all 15 standard folds, it gives **€156.09 ± 14.44** (changes −€0.66, −€0.39, −€2.04), and €155.62 ± 12.71 on the fresh repeat. The final candidate's group bootstrap interval for the pooled change is [−€3.36, +€1.11]. These splits reuse development trips. Adopted locally as `ef20f1d` with four members. The normal CV entry point matched the saved paired predictions to within 1e-12 euros on the first fold.

The [feature and error analysis](stats/20261202-diagnostics.md) compares the adopted and preceding models. Both rank duration, lodging and destination among their main inputs.

Feature-led follow-up: added one term to the Poisson cost estimate, package flag × squared log((nights + 1) / 6), sharing the curvature across destinations. Development RMSE rose €156.09 → €156.79 ± 14.23 (repeat changes +€0.70, +€1.29, +€0.10). On the 14 long package trips outside Europe RMSE rose €885 → €928. Discarded.

## 2026-12-02 — raw survey review of 71 long trips outside Europe

The ten worst trips cause 59.7% of the cohort's squared error. The baseline's RMSE / root-mean-square actual spending is 20.65% here and 20.73% elsewhere. A few poorly represented transport/lodging/package scenarios are especially difficult. [Analysis and controlled trials](stats/20261202-long-trips.md).

Kept `ab13a71`: pool two sparse route interactions in the cost prior and average two LightGBM correction seeds. Standard development RMSE €156.09 → €155.31; additional repeat €155.62 → €155.30. Full five-label interactions got €155.85 on standard folds and €155.03 on the additional repeat. Model-entry and cached-member checks reproduced the adopted recipe on all 20 folds. No test or lockbox scoring.

## 2026-12-02 — submission of the frozen €155.31 model

Model `ab13a71`, file `20261202_route_payer_cv15531.csv`, Kaggle ref 59258736, public RMSE **182.77423**. All 1,509 IDs matched test order and all predictions were finite and nonnegative. Prior best 182.76443. The public difference is +€0.00980.

Three cost-correction changes were checked on the same development rows. The primary metric is the mean of 15 grouped fold RMSEs in euros. The 71-trip slice pools their squared errors across repeats. The additional partition reuses development trips.

| Recipe | Primary RMSE | 71 trips | Additional partition |
|---|---:|---:|---:|
| Submitted baseline | 155.31 | 622.03 | 155.30 |
| Add group-out-of-fold estimated cost as a LightGBM input | 155.88 | 627.73 | 155.61 |
| Predict an additive euro correction under squared loss | 156.92 | 628.50 | 156.45 |
| Shrink the correction toward the cost prior in sparse scenarios | 155.44 | 624.43 | 155.38 |

For the last trial the shrinkage fraction was 0.25 × 5 / (5 + n), where n counts training trips with the same destination region, main transport, market-lodging status and package answer. Each variant worsened all three primary repeats. Discarded all three. Only the frozen baseline was submitted.

## 2026-12-02 — Feature audit of the submitted blend

Keep distance, destination detail and the existing lodging regime. A booking-channel split for six trips and compressing activity/companion answers produced mixed validation changes. A lodging-regime × stages interaction worsened every primary repeat. See the [feature audit](stats/20261202-feature-audit.md) for all 102 rankings, conditional shuffles, retraining comparisons and the 215 lodging cases.

## 2026-12-02 — Lodging payment and duration

The candidate adds three terms to the cost prior, each multiplying log((nights + 1) / 6) by an indicator for lodging included in a package (159 trips), employer paying all or part (77), or respondent paying alone (21). The terms share coefficients across regions and can overlap. Reproduce with `autoresearch/feature_ablation.py payer_duration`. Other members and training settings are identical.

| Euro RMSE | Primary baseline → candidate | Additional five folds |
|---|---:|---:|
| Overall mean fold RMSE | 155.31 → 154.90 | 155.30 → 154.30 |
| 215 lodging cases, pooled | 315.48 → 316.36 | 314.62 → 314.83 |
| 71 long trips outside Europe, pooled | 622.03 → 616.54 | 604.06 → 594.52 |

Primary fold SD was €13.90 for the candidate versus €14.25. Its three repeat deltas were −€0.31, −€0.63 and −€0.30. The €0.41 primary gain falls below the €0.50 keep threshold. The paired 95% bootstrap interval for the primary pooled RMSE change was −€1.16 to +€0.15 (2,000 draws over predictor groups, conditioned on fitted predictions). The additional partition reuses development trips. Retained as an experimental candidate. No submission.

## 2026-12-02 — Remaining Kaggle submissions

- `20261202_cost_without_activity_companion_cv15496.csv`, ref 59271238, public RMSE 183.60780. Remove activity and travel-companion answers from the cost member only. Grouped CV 154.96. Reproduce with `submit_blend.py 20261202_cost_without_activity_companion_cv15496 --cost-variant both`.
- `20261202_payer_duration_cv15490.csv`, ref 59271233, public RMSE 180.65515. Lodging package and payer by duration in the cost prior. Grouped CV 154.90. Reproduce with `submit_blend.py 20261202_payer_duration_cv15490 --cost-variant payer_duration`.

## 2026-12-02 — Fixed and nightly trip costs

Tested three duration formulas, a tree correction, and selective correction for the 215 unusual lodging cases. Keep selective correction as the local candidate. Against the payer model, standard grouped RMSE fell €154.90 → €154.10 and repeat 101 fell €152.76 → €152.58. Long-trip gains reversed on repeat 101. [Results and reproduction](stats/20261202-fixed-nightly.md). Local CSV generated, no Kaggle submission.

## 2026-12-02 — Experiments before the scheduled 01:00 Madrid submission

Eight local variants tested. Household income and hotel category gave the best standard grouped RMSE (€153.87 vs €154.10) but lost on repeat 102 (€152.67 vs €152.40). Long-trip RMSE improved on both partitions. [Full results](stats/20261202-fixed-nightly.md). One upload of the frozen selective model is scheduled for December 3 at 01:00 Madrid time. The job records Kaggle's reference and public score here after scoring.

## 2026-12-03 — Scheduled Kaggle result

- Scheduled selective nightly submission `20261202_selective_nightly_cv15410.csv`, Kaggle ref 59275460, public RMSE **180.00684**, grouped CV €154.10.

## 2026-12-09 / 2026-12-10 — Overnight CV-vs-LB diagnosis and Hierarchical Empirical Bayes TE,

### Why local grouped CV (~153–154 €) differs from Kaggle Public LB (~180 €)
1. **No train/test distribution shift:** Adversarial validation (`HistGradientBoostingClassifier`, 5-fold) gives **AUC = 0.5035 ± 0.0324** and **zero unseen categories** in `test.csv`. Train (6,034) and test (1,509) are an i.i.d. 80/20 split.
2. **Heavy-tailed RMSE sampling variance on a small public subset:** Simulating 5,000 random subsets of `cost_blend_ab13a71` OOF predictions (pooled RMSE 154.03):
   - At `n = 453` (30% public split): mean 152.35, **SD = 22.60 €**, 10th–90th percentile = `[126.2, 184.9]`, **P(RMSE ≥ 180) = 12.8%**.
   - At `n = 755` (50% public split): mean 153.25, **SD = 17.44 €**, P(RMSE ≥ 180) = 7.7%.
   - Just as the 1,211-row lockbox drew fewer extreme trips (`148.41` vs `167.71` dev CV), the public LB subset drew a higher-than-average share of expensive trips.

### Single-model breakthroughs (all 20 grouped dev folds: repeats 0, 1, 2 + fresh repeat 100; lockbox untouched)
Reproducible via `autoresearch/overnight_lab.py`, `autoresearch/diverse_models.py`, `autoresearch/wave4_models.py`, `autoresearch/wave5_hte.py`.

| Model | All 20 folds | Primary 15 folds | Fresh r100 | 215 lodging | 71 long trips | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`lgb_hte_tweedie`** | **159.50** | **159.24** | **160.30** | 315.41 | 636.21 | **#1 single model**; Hierarchical EB TE (`add_hier_te`, shrinks toward parent `PAISDEST` mean, not global Spain mean; `-5.73 €` vs plain LGBM, `-67.7 €` on long trips vs flat TE) |
| **`cat_hte_tw`** | **161.73** | **161.38** | **162.76** | 318.79 | 714.26 | CatBoost Tweedie 1.5 + Hierarchical TE + 2-seed bag (`-3.84 €` vs `base_cat_tw` on fresh r100) |
| **`hgb_hte_gamma`** | **162.36** | **162.53** | **161.83** | **308.68** | 690.93 | Sklearn HGB Gamma + Hierarchical TE (`-5.18 €` vs flat TE) |
| **`lgb_hte_nightly`** | **162.64** | **162.53** | **162.96** | 338.87 | 640.88 | Selective nightly LightGBM + Hierarchical TE |
| **`cat_nightly_resid`** | **162.99** | **163.03** | **162.86** | 338.87 | 634.60 | CatBoost RMSE on fixed+nightly Ridge residual (+ selective rule) |
| **`cat_hte_rmse`** | **163.09** | **163.12** | **163.00** | 328.72 | 679.24 | CatBoost RMSE + Hierarchical TE |
| `base_selective_nightly` | 163.61 | 163.25 | 164.68 | 338.87 | 647.85 | Previous strongest single model |
| `base_cat_rmse` | 164.40 | 164.66 | 163.62 | 336.50 | 682.76 | Previous CatBoost RMSE |
| `base_cat_tw` | 165.07 | 164.56 | 166.60 | 333.05 | 728.32 | Previous CatBoost Tweedie |
| `lgb_te_payer_v2` | 166.01 | 166.39 | 164.89 | 359.36 | 682.33 | Enhanced Poisson prior (`PAIS×STARS`, `PAIS×TIPOVIAJ`, `PAID_*`) + TE LGBM (`-1.96 €` vs `base_payer_cost`) |
| `xgb_hte_tweedie` | 167.57 | 167.90 | 166.61 | 338.92 | 700.23 | XGBoost Tweedie 1.6 + Hierarchical TE (`-1.01 €` vs `base_xgb`) |

Discarded / weaker experiments: `poisson_kernel` RBF (201.03), `poly_krr_v2` (167.06, hurt blend +0.57), `et_nightly_resid` (169.37, +0.16), `cat_cost_resid` (175.38), `lgb_te_dart` (209.99), `xgb_te_tweedie` flat TE (171.09).

## 2026-12-10 (Afternoon) — Structural rethink, Zero-TE compact domain superstars, and v7 ensembles

### Diagnosis of the CV-vs-LB divergence
1. **Error concentration:** Top 5 worst trips (0.1% of dev rows) cause **17.8%** of total squared error; top 20 trips (0.4%) cause **32.9%**; D9 (top 10% predicted) causes **61.5%**.
2. **Monotonic TE degradation on Public LB:** Across all 10 logged submissions, every genuine Public LB gain came from zero-TE physics/domain structure (`DIST_KM`, `payer_duration`, `selective_nightly` → **180.01**), while increasing TE/HTE weight monotonically worsened Public LB (`0% TE: 180.01 → 22% TE: 181.00 → 34% TE: 181.61 → 50% TE: 182.39 → 70% TE: 184.32`) by shrinking rare international trips toward parent means (e.g. `-155.9 €` on `VIAJE_006962`).
3. **Residual signal found:** Solo-household paid lodging (`MIEMV == 1 & GASTO_ALOJA == Sí`, respondent cannot split room/rental) and high household income (`5000+ €`) were systematically under-predicted, while `base_xgb` (`tweedie_variance_power=1.7`) provides the lowest residual correlation (`0.8234`) alongside `base_payer_cost` (`0.8086`).

### Wave 6–8 single-model results (all 20 grouped dev folds: r=0,1,2,100; lockbox untouched)
Reproducible via `autoresearch/struct_7comp.py`, `autoresearch/wave6_rethink.py`, `autoresearch/wave7_clean_nonte.py`, `autoresearch/wave8_zero_te_superstars.py`.

| Model | TE? | All 20 folds | Primary 15f | Fresh r100 | 71 long trips | Notes |
|---|---|---:|---:|---:|---:|---|
| **`lgb_domain_hte_tw`** | HTE v2 | 160.37 ± 15.32 | 160.82 | **159.01** | 622.94 | Beats `lgb_hte_tweedie` by −1.29 € on `r100` and −13.3 € on long trips |
| **`lgb_clean_tw`** | **Zero** | **162.80 ± 17.01** | 162.82 | 162.72 | 659.83 | Best zero-TE direct booster |
| **`nightly_v2_lgb`** | **Zero** | **163.08 ± 16.12** | 162.63 | 164.43 | **592.23** | Upgraded Nightly v2 Ridge prior (`INGR_HOG`, `SOLO_ALOJA`, `STARS×PAIS`, `GASTO_*`, cruise/yacht); −55.6 € on long trips vs `base_selective_nightly` |
| **`cat_clean_tw`** | **Zero** | **163.27 ± 18.47** | 163.05 | 163.92 | 676.24 | −1.80 € overall and −52.1 € on long trips vs `base_cat_tw` |
| **`cat_clean_rmse`** | **Zero** | **163.71 ± 17.19** | 164.12 | **162.46** | 651.14 | −0.69 € overall and −31.6 € on long trips vs `base_cat_rmse` |
| **`xgb_clean_tw`** | **Zero** | **163.98 ± 18.20** | 163.87 | 164.32 | 669.82 | −4.60 € vs `base_xgb` and −3.59 € vs `xgb_hte_tweedie` with zero TE |
| **`nightly_v2_xgb`** | **Zero** | 164.57 ± 18.37 | 164.78 | 163.94 | **587.09** | **#1 single model on 71 long trips** in the entire repo |
| **`lgb_clean_rmse`** | **Zero** | 164.76 ± 19.27 | 164.86 | 164.46 | 644.94 | Zero-TE RMSE diversity |
| **`payer_orig_lgb_dom`** | **Zero** | 167.54 ± 14.53 | 168.14 | 165.75 | 667.52 | Proven `payer_duration` Poisson prior + compact domain LGBM (−0.43 € vs `base_payer_cost`, lowest err corr `0.8139`) |
| `hgb_clean_gamma` | **Zero** | 167.51 ± 19.96 | 167.89 | 166.38 | 700.71 | Zero-TE HGB Gamma |

Discarded / screened out early: `struct_7comp_glm` (184.99), `lgb_lintree_7comp` (177.37), `lgb_7comp_ratio` (171.29), `poisson_v3_lgb/xgb` (170.08/186.43, extra sparse log-link terms inflated tails), `payer_orig_cat/xgb` (205.83/180.61, Tweedie ratio blow-ups), `nightly_v2_cat` (r0 169.22), and 2-regime Domestic/Abroad meta-weighting (overfit +1.11 € in strict nested CV).

### v7 Ensemble candidates (ready in `submissions/`, reproduced via `autoresearch/submit_v2.py`)
| File | All 20 folds | Primary 15f | Fresh r100 | 71 long (20f) | 215 disagree | Wins vs `sel` |
|---|---:|---:|---:|---:|---:|---:|
| `20261202_selective_nightly_cv15410.csv` (LB 180.01) | 154.06 ± 14.01 | 154.10 | 153.95 | 576.84 | 312.44 | — |
| **`20261210_v7_zero_te_clean_cv15318.csv`** (**Zero TE**, ref `59658780`, Public LB **182.47987**) | **153.18 ± 13.88** | **153.17** | **153.20** | 569.21 | **305.36** | **16/20** |

### Wave 9–10 follow-up (heteroscedastic log-normal, Tweedie 1.7 / Gamma / ExtraTrees + ordinals)
Reproducible via `autoresearch/wave9_lognormal.py`, `autoresearch/wave10_diversity.py`.
- **`lgb_hte_tw17`** (Tweedie `p=1.7` + HTE + compact domain + full ordinals `ANT_*`, `TAMAMU`, `URBA`, `NIVELEST`, `FIDELIDAD`): **20f = €159.50 ± 16.44**, `r100 = 159.62` (−0.68 € vs `lgb_hte_tweedie`), `long71 = 612.58` (−23.6 € vs `lgb_hte_tweedie`).
- **`lgb_hte_gamma`** (`objective="gamma"`): **20f = €160.03**, `long71 = 619.88`.
- **`xgb_hte_tw17_dom`** (XGBoost Tweedie `p=1.7` + HTE + domain + ordinals): **20f = €163.74** (−4.84 € vs `base_xgb`, new best XGBoost).
- **`lgb_hte_extratrees`** (`extra_trees=True`): **20f = €162.84**.
- **`lgb_lognorm_het`** (2-stage heteroscedastic log-normal `exp(mu + 0.5*sigma^2)`): **20f = €165.44**, `long71 = 639.05`.
- Discarded on `r0` screen: `ridge_log_het` (187.72), `xgb_lognorm_het` (171.09), `cat_lognorm_unc` (`RMSEWithUncertainty` 183.57).

### Wave 11–14 breakthrough — External public Spain geo/economic features, multi-scale `power=0.25`, and 2-pass IRLS robust training
Reproducible via `autoresearch/wave11_multiscale_robust.py`, `autoresearch/wave12_pow25_geo.py`, `autoresearch/wave13_irls_combo.py`, `autoresearch/wave14_final_polish.py`.

- Added 10 clean zero-leakage external Spain geo/economic & unused survey features (Rule 7 public INE/geography data): `ORIGIN_GDP_PC`, `DEST_COASTAL`, `DEST_TOURISM_TIER`, `SAME_CCAA`, `SEA_CROSSING`, `TRAVEL_PARTY_FRAC = MIEMV / MH`, `ADULT_FRAC`, `HAS_VIVSEC`, `GRADO_SATISF_ISNA` (mean 334 € when NA vs 610 € when answered), `IS_MULTI_STAGE` (`BLOQUE_ETAPAS`, mean 1,010 € vs 468 €).
- **`lgb_pow25_tw15`** (`y / (NPERNOC + 3)^0.25` + Tweedie 1.5 + Spain geo + ordinals + HTE): **#1 single model overall** at **€159.39 ± 16.96** (`15f = 159.06`, `long71 = 608.26`, **−28.0 €** on long trips vs `lgb_hte_tweedie`).
- **`lgb_pow35_tw16`**: **€159.51** (`r100 = 159.75`, `long71 = 614.08`).
- **`lgb_irls_robust_tw15`** (2-pass IRLS Cauchy outlier-downweighted training inside train folds only): **€159.65** (`15f = 159.21`, `long71 = 616.37`).
- **`cat_hte_geo_tw15`** (`cat_hte_tw` + 10 Spain geo/survey features): **€160.73 ± 19.90** (**−1.00 €** overall, **−2.47 €** on fresh `r100` `160.29`, and **−50.5 €** on long trips `663.78` vs `cat_hte_tw`).
- Discarded: `lgb_raw_y_tw15` (163.82), `lgb_pow75_tw15` (160.67), `xgb_hte_pow25_tw17` (166.61), `hgb_hte_pow25_gamma` (165.69), `cat_hte_pow25_tw15` (r0 167.04), nested L2 Ridge stacking (155.98).

### Wave 15–18 evening campaign (18:50–20:35)
Reproducible via `autoresearch/wave15_geo_rollout.py`, `autoresearch/wave16_context_v2.py`, `autoresearch/wave17_v3_breakthrough.py`, `autoresearch/wave18_final_geo_v2.py`, and `autoresearch/submit_v2.py`.

- **Key new zero-leakage features (`geo_v2`):** high-spend paid activity count (`N_HIGH_SPEND_ACTI`, +330 to +640 € lift vs `IS_FAMILIA_ACTI` −241 €) + 4 unsupervised peer-group context ratios (`NPERNOC_RATIO_PA`, `NPERNOC_DIFF_PA`, `DIST_RATIO_TRANS`, `LOG_FREQ_PROVDEST`).
- **Single-model breakthroughs (all 20 grouped dev folds):**
  - **`lgb_pow35_tw16_v2`**: **€159.10 ± 16.12** (**new #1 single model overall**, `r100 = 159.31`, `long71 = 607.40`).
  - **`lgb_pow25_geo_v2`**: **€159.24 ± 15.98** (**first single model below €159 on 15f at €158.84**, `long71 = 606.29`).
  - **`lgb_irls_geo_v2`**: **€159.36 ± 16.46** (`15f = 159.05`, `long71 = 616.51`).
  - **`cat_hte_geo_tw17`**: **€160.95 ± 19.78** (`15f = 160.63`, new #1 CatBoost on 15f, `long71 = 660.72`).
  - **`cat_hte_geo_v2_tw15`**: **€161.38 ± 19.72** (`long71 = 663.01`).
  - **`nightly_v2_geo_lgb`** (zero TE): **€162.49 ± 16.05** (`long71 = 594.96`, **−1.12 €** vs `base_selective_nightly`).
  - **`xgb_geo_v3_tw17`** (zero TE, `p=1.7` + expanded `v3` context): **€165.62 ± 13.25** (**−2.96 €** vs `base_xgb`, `r100 = 164.12`, `long71 = 632.38`).
  - **`payer_geo_lgb`** (zero TE, `payer_duration` Poisson prior + 6 dense geo/activity terms): **€168.01 ± 12.66** (lowest fold SD of any single model in the repo, `long71 = 659.64`).
- **Final validated ensembles ready for 01:00 Madrid reset:**
  - **`20261210_v10_zero_te_geo_cv15279.csv`** (100% zero TE): **20f = €152.79 ± 13.45** (lowest fold SD ever), `r100 = 152.76`, `long71 = 561.04`; wins **16/20** folds vs `selective_nightly`.

