# Models de la defensa ETR amb referència al temari

Aquest índex recull les referències de la diapositiva 7 que es poden justificar directament amb els apunts i els components del temari que intervenen en els dos finalistes. El [README](README.md#finalistes) explica les receptes completes i els punts que cal confirmar amb el professorat.

## Cinc referències de la diapositiva 7

| Model | Decisió de modelatge | RMSE mitjà ± DE | Apunts |
|---|---|---:|---|
| [KNN](src/benchmarks.py#L84) | 15 veïns, ponderats per distància | 331,14 ± 35,56 € | [KNN, pàg. 7 i 11–12](docs/MEMDA-Clase%207-KNN.pdf) |
| [CART](src/benchmarks.py#L85-L86) | Profunditat màxima de 9 i mínim de 8 viatges per fulla | 237,08 ± 24,38 € | [CART II, pàg. 19–24](docs/CART-Parte%20II.pdf) |
| [Bosc aleatori](src/benchmarks.py#L87-L88) | 200 arbres, mínim de 2 viatges per fulla i 60 % dels predictors per divisió | 198,63 ± 21,50 € | [Random Forest, pàg. 3 i 5–7](docs/RF-Summary.pdf) |
| [Ridge](src/benchmarks.py#L94) | Penalització L2 amb α = 10 | 239,17 ± 21,82 € | `SuperLearners.R`, línies 176 i 187 |
| [Ridge amb ajust per durada](src/benchmarks.py#L95-L97) | Ajust de la despesa per √(nits + 5) i retorn a euros | 200,76 ± 20,24 € | Mateixa base de regressió penalitzada |

Són referències internes. L’RMSE és la mitjana dels [20 plecs de validació per grups](src/evaluation/validation.py#L53), amb la desviació estàndard mostral. El material de classe `SuperLearners.R` esmenta Ridge en classificació i presenta la regressió penalitzada amb Lasso i Elastic Net. Nosaltres apliquem la penalització L2 a la predicció de despesa.

Per reproduir les tres primeres files, prepareu [l’entorn i els CSV](README.md#reproducció) i executeu `uv run --frozen python -m src.benchmarks course`. L’opció `costs` calcula les dues variants de Ridge i la comparació regional de la diapositiva 7.

## Components del temari als dos finalistes

| Tècnica | On s’aplica | Apunts |
|---|---|---|
| Regressió de vectors de suport | [SVR de grau 2 amb C = 112 i ε = 8 a Tarifa 3](src/finalists.py#L59) | `MEMDA-SVM.pdf`, pàg. 19–22 |
| Boosting d’arbres | [LightGBM a Tarifa 3](src/finalists.py#L48-L52) i [dos LightGBM i un CatBoost a v26 compacta](src/finalists.py#L75-L94) | [Boosting, pàg. 10–14](docs/General-Summary.pdf) |
| Veïns propers | [Calibratge de preu](src/prediction/price_knn.py#L30) de tots dos finalistes, amb un màxim de 128 veïns d’altres perfils | [KNN](docs/MEMDA-Clase%207-KNN.pdf) |

El [registre dels 43 enviaments](presentation/Registre_ETR.md) inclou Tarifa 3 i v26 compacta. El [mapa de la diapositiva 7](README.md#mapa-de-la-diapositiva-7) enllaça les deu implementacions. Aquests dos documents descriuen els resultats i les configuracions sense atribuir-los una aprovació docent.
