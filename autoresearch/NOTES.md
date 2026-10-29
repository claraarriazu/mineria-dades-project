# autoresearch journal

What was tried, what worked and why. Newest at the bottom.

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

Gap dev → public ≈ 14 €: expected optimism from tuning ~10 knobs on the same CV folds plus noise of the public subset. If later gaps grow, we are overfitting the dev CV.
