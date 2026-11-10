# Proves per reduir el sobreajust

Variants que redueixen la variància, totes KNN, comparades sobre els mateixos folds.
CV agrupat 5-fold × 1 repetició/ns. Referència: model final v7 (`9f9fc11`). Regla del projecte: un canvi es queda si millora com a mínim 0,5 € el test.

Nota: en un KNN el RMSE train és artificialment baix (cada viatge és el seu propi veí), per això el criteri és el RMSE test, no el gap.

## Resultat

| variant | RMSE test | sd test | RMSE train | gap test − train | diferència vs v7 | folds que millora vs v7 |
|---|---|---|---|---|---|---|
| Model final (7) tal com és | 182.48 | 14.60 | 97.86 | 84.62 | 0.00 | 0/5 |
| Model triat (5) tal com és | 183.57 | 18.05 | 82.31 | 101.26 | 1.09 | 3/5 |
| A. Mitjana de les prediccions de v5 i v7 | 182.04 | 16.57 | 88.40 | 93.64 | -0.43 | 3/5 |
| B. v7 amb 18 distàncies apreses (en lloc de 9) | 181.79 | 14.34 | 97.34 | 84.45 | -0.69 | 2/5 |
| C. v7 amb k = 30 (en lloc de 20) | 183.08 | 15.28 | 104.18 | 78.90 | 0.60 | 2/5 |
| D. v7 amb 400 passos (en lloc de 800) | 185.03 | 14.80 | 112.84 | 72.19 | 2.55 | 1/5 |
| E. v7 amb correcció d'etapa 2 × 0,5 (en lloc de 1) | 183.28 | 16.50 | 104.23 | 79.05 | 0.80 | 3/5 |

## RMSE test per variant (min, Q1, mediana, mitjana, Q3, max, sd)

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| Model final (7) tal com és | 164.69 | 171.37 | 185.90 | 182.48 | 188.99 | 201.43 | 14.60 |
| Model triat (5) tal com és | 163.99 | 169.42 | 181.86 | 183.57 | 194.64 | 207.94 | 18.05 |
| A. Mitjana de les prediccions de v5 i v7 | 163.20 | 168.82 | 183.05 | 182.04 | 191.04 | 204.10 | 16.57 |
| B. v7 amb 18 distàncies apreses (en lloc de 9) | 163.19 | 171.53 | 185.92 | 181.79 | 189.19 | 199.09 | 14.34 |
| C. v7 amb k = 30 (en lloc de 20) | 164.08 | 171.25 | 188.11 | 183.08 | 189.85 | 202.11 | 15.28 |
| D. v7 amb 400 passos (en lloc de 800) | 167.76 | 171.26 | 191.83 | 185.03 | 192.24 | 202.07 | 14.80 |
| E. v7 amb correcció d'etapa 2 × 0,5 (en lloc de 1) | 164.04 | 170.50 | 185.72 | 183.28 | 190.59 | 205.54 | 16.50 |

## RMSE test per fold

| repeticio | fold | v7 | v5 | mitjana_v5_v7 | v7_bags18 | v7_k30 | v7_400passos | v7_etapa2_05 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 185.90 | 181.86 | 183.05 | 185.92 | 188.11 | 192.24 | 185.72 |
| 0 | 1 | 164.69 | 163.99 | 163.20 | 163.19 | 164.08 | 167.76 | 164.04 |
| 0 | 2 | 201.43 | 207.94 | 204.10 | 199.09 | 202.11 | 202.07 | 205.54 |
| 0 | 3 | 171.37 | 169.42 | 168.82 | 171.53 | 171.25 | 171.26 | 170.50 |
| 0 | 4 | 188.99 | 194.64 | 191.04 | 189.19 | 189.85 | 191.83 | 190.59 |

Generat amb `uv run autoresearch/overfit.py --repeats 1` (949 s).
## Conclusió (1 repetició)

- **C, D i E sí que redueixen el gap** train–test (de 85 a 72–79 €), però **el test empitjora**. És el compromís biaix–variància: suavitzar el model li treu sobreajust, però hi afegeix més biaix del que n'elimina. El model ja és a prop de l'òptim, i un gap més petit no vol dir un model millor.
- **B (més bagging)** guanya 0,69 € i **A (mitjana v5 + v7)** 0,43 €. Totes dues redueixen variància sense afegir biaix, però el guany és dins del soroll entre llavors (±0,5–1 €). Es confirmen amb 3 repeticions a `overfit_confirm.md`.
