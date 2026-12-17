# Quant costa un viatge?

**Grup 6 · Mineria de dades · Grau en Estadística UB–UPC**

Clara Arriazu, Alex Narro, Laia Noguer i Regina Romero

Prediem la despesa total d’un viatge en euros (`GASTOFI_TOTAL`) a partir de l’Enquesta de turisme de residents de l’agost de 2025. Tenim 6.034 viatges amb despesa coneguda i 1.509 per predir.

[Com executar el projecte](#reproducció) · [PowerPoint](presentation/Defensa_ETR.pptx) · [PDF](presentation/Defensa_ETR.pdf) · [Models i temari](MODELS_KAGGLE.md) · [Guia d’edició](presentation/README.md)

## Guia per al professor

Cada apartat de les instruccions de la defensa, amb la diapositiva i el lloc del repositori on es pot comprovar.

| Apartat | Diapositiva | On mirar |
|---|---|---|
| S1 Negoci i KPI | 2 | [Normes i mètrica](docs/competition.md) i [fórmules dels KPI](src/evaluation/scorecard.py) |
| S2 Metodologia CRISP-DM | 3 | [Del qüestionari a la predicció](#del-qüestionari-a-la-predicció) |
| S3 EDA, absents, outliers i repetits | 4 | [Quadern d’EDA](notebooks/01_eda_limpieza.Rmd) i [descripció dels CSV](docs/data-notes.md) |
| S3 Enginyeria de variables i dades de l’INE | 5 | [Variables](src/preprocessing/features.py#L469), [tarifes de l’INE](src/preprocessing/external_ine.py) i [costos](src/modeling/priors.py#L1715) |
| S4 Preparació i validació | 6 | [Particions per grups](src/evaluation/validation.py#L53-L60) |
| S5 Models de classe i taula resum | 7 | [Models i temari](MODELS_KAGGLE.md), [mapa de la diapositiva 7](#mapa-de-la-diapositiva-7) i [codi de comparació](src/benchmarks.py) |
| S6 Finalista alternatiu: v26 compacta | 8 | [Recepta de v26 compacta](src/finalists.py#L75-L94) |
| S6 Model escollit: Tarifa 3 | 9 | [Recepta de Tarifa 3](src/finalists.py#L46-L72) |
| S6 Validació, biaix i sobreajust | 10, 11 i annex 14 | [Com llegir els resultats](#com-llegir-els-resultats) i [registre de la defensa](presentation/Registre_ETR.md) |
| Reproducció | Annex 15 | [Reproducció](#reproducció) |
| Fonts i ús de la IA | 13 | [Fonts i ús de la IA](#fonts-i-ús-de-la-ia) |

Els dos lliuraments es generen només amb `src/finalists.py` i els mòduls de `src/` que importa. Les carpetes [`autoresearch/`](autoresearch/) i [`src/legacy/`](src/legacy/) són **codi històric** de les proves anteriors i no intervenen en els finalistes.

El [registre de 43 enviaments](presentation/Registre_ETR.md) inclou **els dos finalistes i 41 enviaments més**. La [diapositiva 7](presentation/Defensa_ETR.pdf#page=7) compara deu models en els mateixos 20 plecs, incloses referències internes sense enviament propi.

## Finalistes

| Model | RMSE intern ± DE | RMSE públic de Kaggle | Recepta exacta |
|---|---:|---:|---|
| **Tarifa 3** · primera opció | 128,76 ± 10,38 € | 181,67811 € | [Codi i pesos per destinació](src/finalists.py#L46-L72) |
| **v26 compacta** | 135,24 ± 9,85 € | 177,89417 € | [Components 2, 4 i 6](src/finalists.py#L75-L94) de la [v26 original](experiments/recipes/v26_src_pure.json) |

**Tarifa 3** va obtenir l’RMSE mitjà més baix en validació interna. Combina [SVR quadràtic amb C = 112 i ε = 8, Kernel Ridge radial i LightGBM](src/finalists.py#L48-L64). Els pesos són 50/20/30 % a Espanya i la resta d’Europa i 75/10/15 % a la resta del món. La [correcció de la mitjana m](src/finalists.py#L66-L72) afegeix 0,317 × √max(m, 1) i fixa un mínim de 14 € abans del calibratge.

**v26 compacta** va obtenir el millor resultat públic dels dos. Fa la mitjana de dos LightGBM de 1.500 i 1.050 arbres i un CatBoost de 4.500 iteracions, amb una llavor per component.

Tots dos utilitzen [tarifes hoteleres agregades de l’INE](src/preprocessing/external_ine.py), [costos regionals](src/modeling/priors.py#L1715), [calibratge per veïns](src/prediction/price_knn.py#L30) i [ajust de viatges recurrents](src/prediction/predict.py#L86). El [GLM Poisson-gamma](src/modeling/priors.py#L523-L530) utilitza `TweedieRegressor` amb enllaç logarítmic i [potència 1,35](src/preprocessing/features.py#L617).

### Com es relacionen amb el temari?

- **Kernel Ridge a Tarifa 3.** Apliquem la regularització L2 de Ridge amb un [nucli radial](src/modeling/models.py#L1116-L1130) per captar relacions no lineals entre viatges. El material de classe `SuperLearners.R` esmenta Ridge a la línia 176 i `MEMDA-SVM.pdf` explica el truc del nucli i l’RBF a les pàgines 12 i 22. Hem combinat aquests conceptes al projecte. L’SVR polinòmic és un predictor separat.
- **Costos dels dos finalistes.** Hem aplicat conceptes d’altres assignatures del grau en un model lineal generalitzat amb enllaç logarítmic i distribució composta de Poisson-gamma. L’enllaç manté la mitjana prevista positiva i la variància augmenta amb la despesa esperada. Amb potència 1,35, la distribució admet imports positius continus i també el valor zero.

Els apunts revisats no expliciten aquestes dues aplicacions completes. Cal confirmar-ne l’admissibilitat amb el professorat segons les [instruccions de defensa, pàg. 2](https://campusvirtual.ub.edu/mod/resource/view.php?id=7615524).

## Del qüestionari a la predicció

```mermaid
flowchart TD
    A["6.034 viatges amb despesa coneguda"] --> B["Validació per grups · 4.823 viatges"]
    B --> C["Preparem les variables i entrenem els models dins de cada plec"]
    C --> D["Estimem la despesa dels viatges del plec reservat"]
    D --> E["Comparem els errors dels 10 models en 20 plecs"]
    E --> F["Seleccionem dues configuracions"]
    F --> G["Reentrenem cada configuració per separat amb els 6.034 viatges"]
    G --> H["Estimem els imports i apliquem els ajustos de cada model"]
    I["1.509 viatges de test"] --> H
    H --> J["Comprovem els identificadors i els imports · un CSV per model"]
```

Per a la comparació interna reservem 1.211 viatges i treballem amb els 4.823 restants. Els registres amb predictors idèntics sempre cauen al mateix plec. Conservem l’ordre dels identificadors del fitxer de test i excloem `ID` dels predictors.

## Guia de lectura del codi

Comenceu per [`src/benchmarks.py`](src/benchmarks.py) per seguir la comparació o per [`src/finalists.py`](src/finalists.py) per veure com es genera cada lliurament. Les rutes, la llavor 2026 i les repeticions es defineixen a [`src/config.py`](src/config.py).

| Etapa | Què fa el codi | On mirar |
|---|---|---|
| Exploració | Analitza la despesa, les respostes absents i les primeres variables | [Quadern d’EDA](notebooks/01_eda_limpieza.Rmd) i [primer KNN](notebooks/02_modelo_knn.Rmd) |
| Preprocessament | Neteja les respostes, distingeix preguntes que no pertoquen i construeix variables per plec | [Neteja](src/preprocessing/data_prep.py#L96), [variables](src/preprocessing/features.py#L469) i [geografia](src/preprocessing/geo.py) |
| Modelització | Estima costos i entrena els predictors amb les dades de cada plec | [Costos](src/modeling/priors.py), [estimadors](src/modeling/models.py) i [entrenament](src/modeling/train.py) |
| Avaluació | Defineix els grups, calcula les mètriques i registra els experiments | [Particions](src/evaluation/validation.py), [KPI](src/evaluation/scorecard.py) i [registre](src/evaluation/tracking.py) |
| Predicció | Calibra els imports amb altres perfils i comprova els viatges recurrents | [Veïns](src/prediction/price_knn.py) i [ajustos](src/prediction/predict.py#L86) |
| Historial | Conserva receptes, proves i resultats anteriors a la selecció final | [Receptes](experiments/recipes/), [experiments](experiments/summary.md), [codi anterior](src/legacy/) i [arxiu del 13 de desembre](autoresearch/archive/2026-12-13-v26.md) |

## Reproducció

### 1. Preparar l’entorn

Calen Git, `uv` i accés a les dades de la competició. Si ja teniu el repositori, obriu-ne l’arrel i comenceu per `uv sync`. Aquestes ordres s’han provat amb Python 3.13 a Linux. També es poden executar des de WSL.

```bash
git clone --branch main https://github.com/claraarriazu/mineria-dades-project.git
cd mineria-dades-project
uv sync --frozen --python 3.13
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ETR_N_JOBS=1
```

Descarregueu els dos CSV originals de [Kaggle](https://www.kaggle.com/competitions/etr-travel-spending-prediction/data) i deseu-los a `data/raw/train.csv` i `data/raw/test.csv`. Les ordres de Python parteixen dels CSV originals. Els quaderns d’R es poden consultar per separat. Mantingueu les dades, les prediccions i la memòria cau fora de Git.

### 2. Generar les dues prediccions

Cada ordre entrena un finalista, crea un CSV a `submissions/` i deixa intactes els fitxers existents. Si ja existeix el nom de sortida, trieu-ne un de nou amb `--output` i adapteu també l’ordre de comprovació. Cap ordre envia fitxers a Kaggle.

```bash
uv run --frozen python -m src.finalists tarifa_3 --output submissions/20261216_tarifa_3_svr_rbf_lgb_cv12876.csv
uv run --frozen python -m src.finalists v26_compacta --output submissions/20261216_v26_compact_hotel_cv13524.csv
```

Amb les versions de `uv.lock` a Linux, els dos CSV han coincidit byte a byte amb els lliurats. Per comprovar els 1.509 identificadors en ordre, els imports i l’empremta SHA-256 de cada fitxer, executeu les ordres següents.

```bash
uv run --frozen python tests/check_submission.py submissions/20261216_tarifa_3_svr_rbf_lgb_cv12876.csv --sha256 28962aec605553135ee4e6fa4d5135cfd581574600b12dec01ec225bec9ef94e
uv run --frozen python tests/check_submission.py submissions/20261216_v26_compact_hotel_cv13524.csv --sha256 74afa23c4f86c83993323f9499094ddd2566df540e0fd442c23d416487e064d8
```

### 3. Repetir la validació interna

Cada ordre es pot executar de manera independent. Per començar, `course` reprodueix les tres primeres files de la taula. Els resultats es mostren al terminal. Els models compostos requereixen més temps perquè es tornen a entrenar dins dels plecs.

```bash
uv run --frozen python -m src.benchmarks course
uv run --frozen python -m src.benchmarks costs
uv run --frozen python -m src.benchmarks v36
uv run --frozen python -m src.benchmarks v47
uv run --frozen python -m src.benchmarks v26_compacta
uv run --frozen python -m src.benchmarks tarifa_3
```

## Mapa de la diapositiva 7

| Opció | Models | Codi i configuracions |
|---|---|---|
| `course` | KNN, CART i bosc aleatori | [Models de referència](src/benchmarks.py#L81-L88) |
| `costs` | Ridge, Ridge amb ajust per durada i costos regionals | [Dues regressions i combinació 55/45](src/benchmarks.py#L91-L101) |
| `v36` | v36 | [Set components i pesos](experiments/recipes/v36_lecture_champion.json) |
| `v47` | v47 | [Base v46](experiments/recipes/v46_lecture_champion.json) i [calibratge de v47](src/benchmarks.py#L112-L120) |
| `v26_compacta` | v26 compacta | [Recepta final](src/finalists.py#L75-L94) |
| `tarifa_3` | Tarifa 3 | [Recepta final](src/finalists.py#L46-L72) |

### Com llegir els resultats

Fem quatre repeticions de cinc plecs per grups. Ordenem els models per la mitjana dels 20 RMSE en euros i mostrem la desviació estàndard mostral entre plecs. Amb les 19.292 prediccions fora de mostra calculem el MAE, el percentil 95 de l’error absolut i l’R². Calculem el biaix com la mitjana de les diferències entre la predicció i la despesa observada. Un valor negatiu indica que subestimem la despesa.

Per comprovar les fórmules sense entrenar cap model, executeu `uv run --frozen python -m tests.test_scorecard`.

## Fonts i ús de la IA

- [Normes de la competició](docs/competition.md) i [descripció dels CSV](docs/data-notes.md).
- Tarifes mitjanes diàries de l’INE de l’agost de 2025 per [categoria hotelera](https://www.ine.es/jaxiT3/Datos.htm?t=2058) i [província](https://www.ine.es/jaxiT3/Datos.htm?t=2059). Són agregats públics que fem servir com a predictors.
- La IA ha ajudat a integrar els scripts, documentar les configuracions i verificar les prediccions. La diapositiva 13 explica l’exemple de Ridge. El [registre de la defensa](presentation/Registre_ETR.md) permet contrastar les configuracions i els resultats.
