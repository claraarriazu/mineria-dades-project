# 2. VDM + 3 distàncies apreses (`4dbec06`): estadístiques

Comparació amb les altres versions: [summary.md](summary.md).

Generat amb `uv run autoresearch/stats.py --commit 4dbec06`.
CV agrupat 5-fold × 3 repeticions sobre el dev (4823 files; el lockbox no es fa servir).

## RMSE train i test (€), sobre els 15 ajustos

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| RMSE train | 159.16 | 168.63 | 171.64 | 170.07 | 172.70 | 174.86 | 4.29 |
| RMSE test | 149.86 | 176.75 | 196.45 | 192.34 | 204.87 | 227.31 | 20.36 |

RMSE train amb tot `train.csv` (in-sample): 163.86 €

## Estadístiques de l'output (€)

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| Y real (train.csv) | 13.95 | 156.43 | 346.25 | 508.66 | 662.00 | 6058.05 | 558.08 |
| Y predita train (in-sample) | 44.81 | 150.60 | 353.45 | 499.63 | 662.49 | 4865.28 | 518.78 |
| Y predita CV (out-of-fold, rep. 0) | 49.08 | 153.59 | 362.94 | 503.01 | 666.05 | 6769.30 | 522.68 |
| Y predita test Kaggle | 46.76 | 144.95 | 366.66 | 500.31 | 672.79 | 4459.16 | 499.50 |

## RMSE per fold (€)

| repeticio | fold | rmse_train | rmse_test |
|---|---|---|---|
| 0 | 0 | 172.50 | 196.45 |
| 0 | 1 | 173.96 | 167.38 |
| 0 | 2 | 169.11 | 208.59 |
| 0 | 3 | 172.58 | 176.76 |
| 0 | 4 | 168.15 | 193.40 |
| 1 | 0 | 170.03 | 199.37 |
| 1 | 1 | 168.14 | 205.45 |
| 1 | 2 | 159.16 | 227.31 |
| 1 | 3 | 172.81 | 172.57 |
| 1 | 4 | 170.23 | 198.78 |
| 2 | 0 | 173.61 | 191.52 |
| 2 | 1 | 171.64 | 149.86 |
| 2 | 2 | 171.64 | 204.29 |
| 2 | 3 | 174.86 | 176.75 |
| 2 | 4 | 162.67 | 216.59 |
