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
