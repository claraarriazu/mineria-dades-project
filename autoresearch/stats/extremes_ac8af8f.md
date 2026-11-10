# Filtre per a casos extrems sobre 5. + segona etapa (residus) (`ac8af8f`)

Suggeriment del professor: després del model, tractar a part els casos extrems.
Cas extrem = predicció per sobre del percentil 90% de la despesa real del train del fold. Tot s'ajusta només amb el train del fold (sense fuita).

- **base**: el model tal com és.
- **calib_lineal** (opció 1a): `y = a + b · predicció` per a tots els viatges; a i b s'aprenen amb prediccions out-of-fold d'un CV intern de 5 folds dins del train.
- **calib_cua** (opció 1b): només els casos extrems s'estiren, `predicció + b · (predicció − t)`; b del mateix CV intern.
- **k_petit** (opció 2): els casos extrems fan servir un KNN amb k = 5 (en lloc de 12): menys mitjana, menys compressió.

CV agrupat 5-fold × 1 repetició/ns, mateixos folds per a totes les variants. Regla del projecte: un canvi es queda si millora com a mínim 0,5 €.

## Resultat

| variant | RMSE test | sd | diferència vs base | folds que millora | RMSE viatges cars (y > P90) | predicció max |
|---|---|---|---|---|---|---|
| base | 183.57 | 18.05 | 0.00 | 0/5 | 477.02 | 4807.99 |
| calib_lineal | 184.80 | 17.33 | 1.23 | 1/5 | 480.19 | 4817.42 |
| calib_cua | 184.13 | 17.38 | 0.56 | 0/5 | 479.09 | 4839.93 |
| k_petit | 188.15 | 16.38 | 4.58 | 1/5 | 492.02 | 4874.41 |

## RMSE test per variant (min, Q1, mediana, mitjana, Q3, max, sd)

|  | min | Q1 | mediana | mitjana | Q3 | max | sd |
|---|---|---|---|---|---|---|---|
| base | 163.98 | 169.42 | 181.86 | 183.57 | 194.64 | 207.94 | 18.05 |
| calib_lineal | 166.56 | 170.65 | 182.71 | 184.80 | 196.14 | 207.93 | 17.33 |
| calib_cua | 165.72 | 170.48 | 181.86 | 184.13 | 194.64 | 207.94 | 17.38 |
| k_petit | 170.25 | 178.81 | 181.40 | 188.15 | 200.52 | 209.76 | 16.38 |

## Paràmetres apresos per fold

| repeticio | fold | t | a_lin | b_lin | b_tail | n_extreme |
|---|---|---|---|---|---|---|
| 0 | 0 | 1080.30 | 8.73 | 0.99 | 0.00 | 68 |
| 0 | 1 | 1076.66 | -2.07 | 1.02 | 0.01 | 89 |
| 0 | 2 | 1085.85 | 5.47 | 1.00 | 0.00 | 82 |
| 0 | 3 | 1065.04 | -3.00 | 1.02 | 0.02 | 95 |
| 0 | 4 | 1071.01 | 8.71 | 0.99 | 0.00 | 101 |

## RMSE per fold

| repeticio | fold | base | calib_lineal | calib_cua | k_petit |
|---|---|---|---|---|---|
| 0 | 0 | 181.86 | 182.71 | 181.86 | 181.40 |
| 0 | 1 | 163.98 | 166.56 | 165.72 | 170.25 |
| 0 | 2 | 207.94 | 207.93 | 207.94 | 209.76 |
| 0 | 3 | 169.42 | 170.65 | 170.48 | 178.81 |
| 0 | 4 | 194.64 | 196.14 | 194.64 | 200.52 |

Generat amb `uv run autoresearch/extremes.py --commit ac8af8f --repeats 1` (730 s).
## Conclusió

**Cap de les dues opcions millora el model**: totes empitjoren l'RMSE (+0,56 a +4,58 €), i no n'hi ha cap que millori com a mínim 0,5 €. Per això no s'han fet les altres 2 repeticions.

El motiu es veu als paràmetres apresos. La recalibració dona `b ≈ 1,00` i `a ≈ 0` a tots els folds, i l'estirament de la cua `b ≈ 0`. Les prediccions de la versió 5 **ja estan ben calibrades**, també als viatges cars: quan el model prediu 2000 €, la mitjana real també és d'uns 2000 €. No hi ha cap biaix sistemàtic per corregir.

Que les prediccions tinguin un rang més estret que la Y real (max ≈ 4300 € contra 6058 €) no és un error. És el que fa qualsevol model que minimitza l'RMSE: prediu el valor esperat donades les variables, i aquest valor sempre varia menys que la Y real. L'error gran als viatges cars (≈ 477 €) és **variància irreductible**: les variables no permeten distingir dos viatges semblants quan un ha costat 1500 € i l'altre 5000 €. Estirar les prediccions només afegeix error. Amb k = 5 el KNN fa menys mitjana i és més sorollós, per això empitjora més.
