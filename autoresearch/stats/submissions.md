# Estadístiques de l'output de cada versió (test de Kaggle, €)

Generat amb `uv run autoresearch/submission_stats.py`, a partir dels CSV de `submissions/`
(prediccions de les 1509 files de `test.csv`). La primera fila és la Y real de `train.csv`.
CV = RMSE de validació creuada; Kaggle = RMSE públic. 🏆 millor Kaggle, ✅ model final.
Comparació de RMSE train/test de cada versió: [summary.md](summary.md).

| versió | fitxer | CV | Kaggle | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|---|---|---|
| **Y real (train.csv)** |  |  |  | 13.95 | 156.43 | 346.25 | 508.66 | 662.00 | 6058.05 | 558.08 |
| KNN k = 6 (no enviat) (`–`) | 20261029_knn_k6_cv282.csv | 282 | – | 43.55 | 178.35 | 388.65 | 508.32 | 688.65 | 4168.16 | 478.81 |
| 2. VDM + 3 distàncies apreses (`4dbec06`) | 20261029_knn_vdm_bag3_cv192.csv | 192.34 | 206.47 | 46.76 | 144.95 | 366.66 | 500.31 | 672.79 | 4459.16 | 499.50 |
| 3. + nucli gaussià (`0f0931d`) | 20261029_knn_vdm_kernel_cv189.csv | 189.34 | 195.42 | 44.13 | 147.99 | 365.09 | 498.26 | 672.53 | 4261.07 | 493.58 |
| 4. + trams de nits (`1b83f98`) | 20261030_knn_vdm_nightband_bag6_cv187.csv | 186.78 | 194.96 | 44.20 | 166.10 | 359.57 | 500.65 | 673.63 | 4163.26 | 499.05 |
| 🏆 5. + segona etapa (residus) (`ac8af8f`) | 20261030_knn_vdm_resid_bag9_cv185.csv | 184.64 | 188.04 | 41.30 | 162.54 | 363.07 | 504.03 | 679.11 | 4228.64 | 505.36 |
| 6. + distància pròpia a l'etapa 2, k = 20 (`a251c06`) | 20261030_knn_boost2_k20_bag9_cv183.csv | 182.65 | 192.17 | 44.71 | 163.72 | 363.86 | 507.89 | 686.67 | 4258.50 | 509.81 |
| ✅ 7. Model final (simplificat) (`9f9fc11`) | 20261030_knn_boost2_k20_bag9_final_cv182.csv | 182.46 | 190.61 | 43.87 | 163.72 | 362.42 | 506.51 | 681.70 | 4272.46 | 508.11 |
