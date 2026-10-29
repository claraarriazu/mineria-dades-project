# autoresearch journal

What was tried, what worked and why. Newest at the bottom.

## Baseline
Naive KNN from notebooks/02_modelo_knn.Rmd ported to PyTorch: all columns, one-hot + median impute + standardize, Euclidean, k=6, target in euros. Scored on raw train.csv (the R notebook used the cleaned data minus 3 outliers, so numbers differ slightly).
