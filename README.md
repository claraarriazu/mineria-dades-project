# mineria-dades-project
Mineria de dades: the Kaggle competition **ETR Travel Spending Prediction Challenge** (predicting `GASTOFI_TOTAL`).

## Defensa ETR

[PowerPoint editable](presentation/Defensa_ETR.pptx) · [PDF](presentation/Defensa_ETR.pdf) · [Guia d’edició](presentation/README.md) · [Models i temari](MODELS_KAGGLE.md)

El [registre de 43 enviaments](presentation/Registre_ETR.md) inclou **els dos finalistes i 41 enviaments més**. La [diapositiva 7](presentation/Defensa_ETR.pdf#page=7) compara deu models en els mateixos 20 plecs, incloses referències internes sense enviament propi.

## Finalistes

| Model | RMSE intern ± DE | RMSE públic de Kaggle | Recepta exacta |
|---|---:|---:|---|
| **Tarifa 3** · primera opció | 128,76 ± 10,38 € | 181,67811 € | [Codi i pesos per destinació](src/finalists.py#L46-L72) |
| **v26 compacta** | 135,24 ± 9,85 € | 177,89417 € | [Components 2, 4 i 6](src/finalists.py#L75-L94) de la [v26 original](experiments/recipes/v26_src_pure.json) |

**Tarifa 3** va obtenir l’RMSE mitjà més baix en validació interna. Combina [SVR quadràtic amb C = 112 i ε = 8, Kernel Ridge radial i LightGBM](src/finalists.py#L48-L64). Els pesos són 50/20/30 % a Espanya i la resta d’Europa i 75/10/15 % a la resta del món. La [correcció de la mitjana m](src/finalists.py#L66-L72) afegeix 0,317 × √max(m, 1) i fixa un mínim de 14 € abans del calibratge.

**v26 compacta** va obtenir el millor resultat públic dels dos. Fa la mitjana de dos LightGBM de 1.500 i 1.050 arbres i un CatBoost de 4.500 iteracions, amb una llavor per component.

Tots dos utilitzen [tarifes hoteleres agregades de l’INE](src/external_ine.py), [costos regionals](src/priors.py#L1715), [calibratge per veïns](src/price_knn.py#L30) i [ajust de viatges recurrents](src/predict.py#L86). El [GLM Poisson-gamma](src/priors.py#L523-L530) utilitza `TweedieRegressor` amb enllaç logarítmic i [potència 1,35](src/features.py#L616).

### Com es relacionen amb el temari?

- **Kernel Ridge a Tarifa 3.** Apliquem la regularització L2 de Ridge amb un [nucli radial](src/models.py#L1116-L1130) per captar relacions no lineals entre viatges. El material de classe `SuperLearners.R` esmenta Ridge a la línia 176 i `MEMDA-SVM.pdf` explica el truc del nucli i l’RBF a les pàgines 12 i 22. Hem combinat aquests conceptes al projecte. L’SVR polinòmic és un predictor separat.
- **Costos dels dos finalistes.** Hem aplicat conceptes d’altres assignatures del grau en un model lineal generalitzat amb enllaç logarítmic i distribució composta de Poisson-gamma. L’enllaç manté la mitjana prevista positiva i la variància augmenta amb la despesa esperada. Amb potència 1,35, la distribució admet imports positius continus i també el valor zero.

Els apunts revisats no expliciten aquestes dues aplicacions completes. Cal confirmar-ne l’admissibilitat amb el professorat segons les [instruccions de defensa, pàg. 2](https://campusvirtual.ub.edu/mod/resource/view.php?id=7615524).

## Reproducció

Col·loqueu els CSV originals de Kaggle a `data/raw/train.csv` i `data/raw/test.csv`. Executeu les ordres des de l’arrel en Linux o WSL. Els noms de sortida han d’estar lliures. Per conservar els fitxers existents, el programa rebutja sobreescriure’ls.

```bash
uv sync --frozen --python 3.13
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ETR_N_JOBS=1
uv run --frozen python -m src.finalists tarifa_3 --output submissions/20261216_tarifa_3_svr_rbf_lgb_cv12876.csv
uv run --frozen python -m src.finalists v26_compacta --output submissions/20261216_v26_compact_hotel_cv13524.csv
```

Amb les versions fixades a `uv.lock`, hem reproduït els dos CSV byte a byte a Linux. Per comprovar els 1.509 identificadors en ordre, els imports i l’empremta SHA-256 de cada fitxer, executeu les ordres següents.

```bash
uv run --frozen python tests/check_submission.py submissions/20261216_tarifa_3_svr_rbf_lgb_cv12876.csv --sha256 28962aec605553135ee4e6fa4d5135cfd581574600b12dec01ec225bec9ef94e
uv run --frozen python tests/check_submission.py submissions/20261216_v26_compact_hotel_cv13524.csv --sha256 74afa23c4f86c83993323f9499094ddd2566df540e0fd442c23d416487e064d8
```

## Mapa de la diapositiva 7

Per repetir la validació, executeu `uv run --frozen python -m src.benchmarks` seguit de l’opció de la primera columna. Cada execució utilitza 4.823 viatges, cinc plecs per grups i quatre repeticions. Les [mètriques](src/scorecard.py) es calculen en euros, excepte l’R².

| Opció | Models | Codi i configuracions |
|---|---|---|
| `course` | KNN, CART i bosc aleatori | [Models de referència](src/benchmarks.py#L81-L88) |
| `costs` | Ridge, Ridge amb ajust per durada i costos regionals | [Dues regressions i combinació 55/45](src/benchmarks.py#L91-L101) |
| `v36` | v36 | [Set components i pesos](experiments/recipes/v36_lecture_champion.json) |
| `v47` | v47 | [Base v46](experiments/recipes/v46_lecture_champion.json) i [calibratge de v47](src/benchmarks.py#L112-L120) |
| `v26_compacta` | v26 compacta | [Recepta final](src/finalists.py#L75-L94) |
| `tarifa_3` | Tarifa 3 | [Recepta final](src/finalists.py#L46-L72) |

La IA ha ajudat a integrar els scripts d’entrenament, documentar les configuracions i comprovar els resultats. La reproducció dels finalistes es fa en local i no envia fitxers a Kaggle. Els scripts històrics d’`autoresearch/` que necessiten PyTorch es poden executar amb `uv run --extra autoresearch`.

## Getting the data
The data isn't committed, because the competition rules forbid redistributing it. After cloning:

1. Download `train.csv` and `test.csv` from the competition's **Data** tab on Kaggle.
2. Put them in `data/raw/`:
   ```
   data/raw/train.csv
   data/raw/test.csv
   ```

## Documentació anterior
- [docs/HANDOFF_WORKFLOW.md](docs/HANDOFF_WORKFLOW.md): **Start here for Dec 13 10:00 CET handoff**, current state, 5-stage iteration loop, and reproduction commands
- [docs/competition.md](docs/competition.md): competition description, metric, columns and rules
- [docs/data-notes.md](docs/data-notes.md): facts about the data
- [Trees and ensembles](docs/trees-and-ensembles.md): course PDFs on CART, random forests and boosting
- [Current model and validation](autoresearch/CURRENT.md): start here for the spending model and new experiments
- [Boosting sweeps](autoresearch/boosting.md): run commands for the earlier tree comparisons
- [AGENTS.md](AGENTS.md): conventions and context for AI agents (and for us)
