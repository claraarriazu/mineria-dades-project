# Comparació de versions del model (€)

- ⭐ **Model triat:** 5. + segona etapa (residus) (`ac8af8f`), detall a [ac8af8f.md](ac8af8f.md)
- 🏆 **Millor Kaggle públic:** 5. + segona etapa (residus) (`ac8af8f`), 188.04 €
- ✅ **Model final (actual):** 7. Model final (simplificat) (`9f9fc11`), Kaggle 190.61 €
- 📉 **Millor RMSE test al CV:** 7. Model final (simplificat) (`9f9fc11`), 182.46 €

| Versió | Commit | Kaggle públic | RMSE test (CV) | RMSE train | RMSE test min – max | Predicció test min / mitjana / max |
|---|---|---|---|---|---|---|
| 1. KNN de partida (baseline) | [`5a4c657`](5a4c657.md) | – | 369.55 ± 37.24 | 311.21 ± 8.39 | 311.19 – 438.67 | 43 / 434 / 3484 |
| 2. VDM + 3 distàncies apreses | [`4dbec06`](4dbec06.md) | 206.47 | 192.34 ± 20.36 | 170.07 ± 4.29 | 149.86 – 227.31 | 47 / 500 / 4459 |
| 3. + nucli gaussià | [`0f0931d`](0f0931d.md) | 195.42 | 189.34 ± 21.18 | 101.94 ± 5.27 | 153.12 – 227.90 | 44 / 498 / 4261 |
| 4. + trams de nits | [`1b83f98`](1b83f98.md) | 194.96 | 186.78 ± 21.69 | 102.05 ± 4.89 | 148.88 – 226.51 | 44 / 501 / 4163 |
| ⭐ 🏆 5. + segona etapa (residus) | [`ac8af8f`](ac8af8f.md) | 188.04 | 184.64 ± 21.29 | 82.89 ± 5.19 | 147.05 – 224.33 | 41 / 504 / 4229 |
| 6. + distància pròpia a l'etapa 2, k = 20 | [`a251c06`](a251c06.md) | 192.17 | 182.65 ± 20.85 | 96.69 ± 4.55 | 141.01 – 216.37 | 45 / 508 / 4258 |
| ✅ 📉 7. Model final (simplificat) | [`9f9fc11`](9f9fc11.md) | 190.61 | 182.46 ± 20.54 | 98.35 ± 4.63 | 141.04 – 213.57 | 44 / 507 / 4272 |

## Com llegir-ho

- Les versions van en ordre cronològic; cada una afegeix una millora a l'anterior.
- **RMSE test (CV)**: error en euros als viatges que el model no ha vist (fold de validació). Mitjana ± sd sobre els 15 ajustos (5 folds × 3 repeticions). Més baix és millor.
- **RMSE train**: error als mateixos viatges amb què s'ha entrenat. La diferència amb el test mesura el sobreajust (en un KNN cada viatge és el seu propi veí).
- **Kaggle públic**: puntuació real al leaderboard. No l'hem fet servir per triar res (regla 11).
- **Predicció test**: rang i mitjana de les prediccions al `test.csv` de Kaggle. La Y real del train va de 14 a 6058 €, mitjana 509 €.
- Clica el commit per veure totes les estadístiques (min, Q1, mediana, mitjana, Q3, max, sd).
- Model 1 (KNN del notebook R) no és aquí perquè no és Python: Kaggle públic 281.75 €.

Generat amb `uv run autoresearch/stats.py --commit <hash>` (`--summary` només torna a escriure aquest fitxer).
