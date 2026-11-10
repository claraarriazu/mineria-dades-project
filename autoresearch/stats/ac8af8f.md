# 5. + segona etapa (residus) (`ac8af8f`): estadístiques

Comparació amb les altres versions: [summary.md](summary.md).

Generat amb `uv run autoresearch/stats.py --commit ac8af8f`.
CV agrupat 5-fold × 3 repeticions sobre el dev (4823 files; el lockbox no es fa servir).

## RMSE train i test (€), sobre els 15 ajustos

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| RMSE train | 74.48 | 79.77 | 83.19 | 82.89 | 87.28 | 91.10 | 5.19 |
| RMSE test | 147.05 | 169.70 | 181.86 | 184.64 | 198.92 | 224.33 | 21.29 |

RMSE train amb tot `train.csv` (in-sample): 84.80 €

## Estadístiques de l'output (€)

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| Y real (train.csv) | 13.95 | 156.43 | 346.25 | 508.66 | 662.00 | 6058.05 | 558.08 |
| Y predita train (in-sample) | 7.68 | 161.03 | 346.00 | 507.45 | 663.04 | 6072.95 | 543.94 |
| Y predita CV (out-of-fold, rep. 0) | 44.53 | 166.38 | 348.73 | 504.66 | 669.52 | 5264.14 | 522.88 |
| Y predita test Kaggle | 41.30 | 162.54 | 363.07 | 504.03 | 679.11 | 4228.64 | 505.36 |

## RMSE per fold (€)

| repeticio | fold | rmse_train | rmse_test |
|---|---|---|---|
| 0 | 0 | 87.53 | 181.86 |
| 0 | 1 | 83.19 | 163.99 |
| 0 | 2 | 76.90 | 207.94 |
| 0 | 3 | 74.85 | 169.42 |
| 0 | 4 | 89.09 | 194.64 |
| 1 | 0 | 83.71 | 174.51 |
| 1 | 1 | 74.48 | 199.28 |
| 1 | 2 | 79.38 | 224.33 |
| 1 | 3 | 91.10 | 162.18 |
| 1 | 4 | 87.03 | 179.88 |
| 2 | 0 | 81.82 | 183.22 |
| 2 | 1 | 84.31 | 147.05 |
| 2 | 2 | 81.03 | 198.56 |
| 2 | 3 | 80.16 | 169.98 |
| 2 | 4 | 88.70 | 212.77 |
