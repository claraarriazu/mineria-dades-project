# Proves per reduir el sobreajust

Variants que redueixen la variància, totes KNN, comparades sobre els mateixos folds.
CV agrupat 5-fold × 3 repetició/ns. Referència: model final v7 (`9f9fc11`). Regla del projecte: un canvi es queda si millora com a mínim 0,5 € el test.

Nota: en un KNN el RMSE train és artificialment baix (cada viatge és el seu propi veí), per això el criteri és el RMSE test, no el gap.

## Resultat

| variant | RMSE test | sd test | RMSE train | gap test − train | diferència vs v7 | folds que millora vs v7 |
|---|---|---|---|---|---|---|
| Model final (7) tal com és | 182.46 | 20.54 | 98.35 | 84.11 | 0.00 | 0/15 |
| Model triat (5) tal com és | 184.64 | 21.29 | 82.89 | 101.76 | 2.18 | 6/15 |
| A. Mitjana de les prediccions de v5 i v7 | 182.60 | 20.93 | 89.00 | 93.60 | 0.13 | 8/15 |
| B. v7 amb 18 distàncies apreses (en lloc de 9) | 181.81 | 20.79 | 97.99 | 83.82 | -0.65 | 9/15 |
| A+B. Mitjana de v5 i v7 amb 18 distàncies | 182.25 | 21.06 | 88.84 | 93.41 | -0.21 | 8/15 |

## RMSE test per variant (min, Q1, mediana, mitjana, Q3, max, sd)

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| Model final (7) tal com és | 141.04 | 168.03 | 184.81 | 182.46 | 197.19 | 213.57 | 20.54 |
| Model triat (5) tal com és | 147.05 | 169.70 | 181.86 | 184.64 | 198.92 | 224.33 | 21.29 |
| A. Mitjana de les prediccions de v5 i v7 | 142.91 | 167.52 | 181.91 | 182.60 | 196.90 | 218.23 | 20.93 |
| B. v7 amb 18 distàncies apreses (en lloc de 9) | 140.03 | 167.53 | 181.94 | 181.81 | 196.85 | 213.58 | 20.79 |
| A+B. Mitjana de v5 i v7 amb 18 distàncies | 142.43 | 167.30 | 181.74 | 182.25 | 196.89 | 218.26 | 21.06 |

## RMSE test per fold

| repeticio | fold | v7 | v5 | mitjana_v5_v7 | v7_bags18 | mitjana_v5_v7bags18 |
|---|---|---|---|---|---|---|
| 0 | 0 | 185.90 | 181.86 | 183.05 | 185.92 | 182.97 |
| 0 | 1 | 164.69 | 163.99 | 163.20 | 163.19 | 162.48 |
| 0 | 2 | 201.43 | 207.94 | 204.10 | 199.09 | 202.96 |
| 0 | 3 | 171.37 | 169.42 | 168.82 | 171.53 | 168.75 |
| 0 | 4 | 188.99 | 194.64 | 191.04 | 189.19 | 191.15 |
| 1 | 0 | 175.45 | 174.51 | 174.07 | 175.08 | 173.85 |
| 1 | 1 | 199.38 | 199.28 | 198.11 | 199.66 | 198.30 |
| 1 | 2 | 213.57 | 224.33 | 218.23 | 213.58 | 218.26 |
| 1 | 3 | 156.72 | 162.18 | 158.47 | 155.99 | 158.12 |
| 1 | 4 | 184.81 | 179.88 | 181.33 | 181.23 | 179.46 |
| 2 | 0 | 182.23 | 183.22 | 181.91 | 181.94 | 181.74 |
| 2 | 1 | 141.04 | 147.05 | 142.91 | 140.03 | 142.43 |
| 2 | 2 | 195.01 | 198.56 | 195.70 | 194.62 | 195.47 |
| 2 | 3 | 164.27 | 169.98 | 166.22 | 163.53 | 165.84 |
| 2 | 4 | 212.10 | 212.77 | 211.80 | 212.58 | 211.99 |

Generat amb `uv run autoresearch/overfit.py --repeats 3 --variants v7_bags18 mitjana_v5_v7 mitjana_v5_v7bags18 --out overfit_confirm` (2222 s).
## Conclusió (3 repeticions, 15 folds)

- **B (18 distàncies apreses) és l'única que passa el llindar**: −0,65 € de mitjana i millora en 9 de 15 folds. Guanya a les tres repeticions (−0,69 / −0,88 / −0,39). Té sentit teòric: el bagging redueix la variància de la distància apresa sense afegir biaix. El gap train–test pràcticament no canvia (84,1 → 83,8), així que la millora ve de predir millor els viatges nous, no de "desajustar" el train.
- **A (mitjana v5 + v7) no aporta res** (+0,13 €). La v5 és més sorollosa (sd més gran, i fins a +11 € en algun fold), i barrejar-la amb la v7 no compensa.
- Totes aquestes proves s'han fet sobre els mateixos folds de dev, així que una millora de 0,65 € pot ser en part optimisme del CV. La comprovació honesta és el lockbox.
