# Comparació de versions del model (€)

- 🏆 **Millor Kaggle públic:** 5. + segona etapa (residus) (`ac8af8f`), 188.04 €
- ✅ **Model final (actual):** 7. Model final (simplificat) (`9f9fc11`), Kaggle 190.61 €
- 📉 **Millor RMSE test al CV:** 7. Model final (simplificat) (`9f9fc11`), 182.46 €

| Versió | Commit | Kaggle públic | RMSE test (CV) | RMSE train | RMSE test min – max | Predicció test min / mitjana / max |
|---|---|---|---|---|---|---|
| 1. KNN de partida (baseline) | [`5a4c657`](5a4c657.md) | – | 369.55 ± 37.24 | 311.21 ± 8.39 | 311.19 – 438.67 | 43 / 434 / 3484 |
| 2. VDM + 3 distàncies apreses | [`4dbec06`](4dbec06.md) | 206.47 | 192.34 ± 20.36 | 170.07 ± 4.29 | 149.86 – 227.31 | 47 / 500 / 4459 |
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
