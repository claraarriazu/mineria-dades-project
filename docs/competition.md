# ETR Travel Spending Prediction Challenge
*Predicción del gasto total de viaje a partir de las características del viajero y del viaje*
Host: Sergi Ramírez Mitjans · Community Prediction Competition · Private

> Source: Kaggle competition pages (Overview, Evaluation, Data, Rules, Discussion), extracted 10 Oct 2026 with Claude in Chrome.
> Verified facts about the actual CSVs live in [data-notes.md](data-notes.md).

## Summary
- **Task type:** supervised regression ("problema de regresión").
- **Target:** `GASTOFI_TOTAL`, the total trip spending in euros. Each row is one trip.
- **Metric:** Root Mean Squared Error (RMSE). Lower is better.
- **Submission:** a CSV with a header and exactly two columns, `ID,GASTOFI_TOTAL`, with one prediction for each `ID` in `test.csv`.
- **Limits:** 5 submissions per day, up to 2 final submissions, teams of at most 5. Kudos only, no points or medals.

## Overview
El objetivo de esta competición es desarrollar un modelo de Machine Learning para regresión capaz de predecir el gasto total realizado durante un viaje (GASTOFI_TOTAL) a partir de las características disponibles sobre el viaje y el viajero.

Cada observación representa un viaje e incluye información relacionada con aspectos como el destino, la duración y las pernoctaciones, el motivo del viaje, el alojamiento, el transporte, las actividades realizadas y diferentes características sociodemográficas.

El reto no consiste únicamente en entrenar un modelo. Los datos mantienen deliberadamente diferentes aspectos que deberán ser tratados por los participantes, por lo que será necesario desarrollar un proceso completo de Machine Learning: exploración de los datos, tratamiento de valores perdidos, preparación de variables categóricas, detección de valores atípicos, ingeniería y selección de características, validación, entrenamiento y optimización de modelos.

Los participantes dispondrán de un conjunto de entrenamiento con el valor real de GASTOFI_TOTAL y de un conjunto de test para el que deberán generar sus predicciones.

Las soluciones serán evaluadas mediante Root Mean Squared Error (RMSE), por lo que una puntuación menor indicará un mejor rendimiento.

El objetivo final es construir un modelo que no solo consiga una buena posición en el leaderboard, sino que sea capaz de generalizar correctamente ante viajes no observados durante el entrenamiento.

### Description
El gasto turístico es el resultado de múltiples factores relacionados tanto con las características del viaje como con las características de las personas que lo realizan. La duración, el destino, el motivo del desplazamiento, el alojamiento, el transporte o el perfil del viajero pueden influir de forma significativa en el gasto final.

En esta competición trabajaremos con datos de viajes para abordar este problema desde una perspectiva de Machine Learning supervisado.

El objetivo será construir un modelo capaz de estimar el gasto total de un viaje utilizando únicamente la información disponible en las variables predictoras.

**El problema.** Cada observación del conjunto de datos representa un viaje. La variable que queremos predecir es GASTOFI_TOTAL. Esta variable representa el gasto total del viaje, expresado en euros. Por tanto, nos encontramos ante un problema de regresión, donde queremos aprender una función:

$$\widehat{GASTOFI\_TOTAL} = f(X_1, X_2, \ldots, X_p)$$

donde $(X_1,\ldots,X_p)$ representan las diferentes características disponibles sobre el viaje, el viajero y su entorno.

**¿Qué información está disponible?** El dataset contiene variables relacionadas con diferentes dimensiones del viaje. Entre ellas podemos encontrar información sobre: destino del viaje; duración y número de pernoctaciones; motivo principal del viaje; tipo de alojamiento; medio de transporte; planificación y reserva del viaje; personas con las que se realiza el viaje; actividades realizadas; características sociodemográficas del viajero; composición y características del hogar.

Las variables categóricas se presentan mediante sus modalidades descriptivas, en lugar de utilizar los códigos numéricos presentes en los datos originales.

**El verdadero reto.** Los datos no se proporcionan completamente preparados para entrenar un modelo. Esta decisión es intencionada. Parte fundamental del reto consiste en analizar los datos y construir vuestro propio pipeline de preprocesamiento y modelización. Durante el desarrollo de la competición tendréis que tomar decisiones sobre aspectos como los valores perdidos, las variables categóricas, posibles valores atípicos, transformaciones, selección de variables o creación de nuevas características. También será necesario establecer una estrategia de validación adecuada que permita determinar si las mejoras observadas durante el desarrollo del modelo realmente se traducen en una mayor capacidad de generalización.

**Train y Test.** La competición proporciona dos conjuntos principales. train.csv contiene las variables predictoras y el valor conocido de GASTOFI_TOTAL. Este conjunto deberá utilizarse para explorar los datos, desarrollar el preprocesamiento, entrenar los modelos y establecer una estrategia de validación. test.csv contiene nuevas observaciones con las mismas variables predictoras, pero sin GASTOFI_TOTAL. El objetivo final será utilizar el modelo desarrollado para generar $\widehat{GASTOFI\_TOTAL}$ para cada una de las observaciones del conjunto de test.

**Una competición, muchas soluciones.** No existe un único camino para resolver el problema. Diferentes estrategias de preprocesamiento, ingeniería de características, validación y modelización pueden producir resultados distintos. Un modelo complejo tampoco garantiza necesariamente mejores resultados. Una correcta comprensión de los datos y una estrategia de validación sólida pueden ser determinantes. El desafío consiste en experimentar de manera razonada, comparar alternativas y construir una solución que sea capaz de generalizar correctamente ante viajes que el modelo no ha observado previamente.

### Prizes & Awards
Kudos. Does not award Points or Medals.

### Participation (as of 10 Oct 2026)
21 Entrants · 5 Participants · 1 Team · 1 Submission

## Evaluation
### Metric
Las submissions serán evaluadas utilizando el Root Mean Squared Error (RMSE) entre el gasto total real de cada viaje y el gasto predicho por el modelo.

$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}$$

donde:
- $n$ es el número de observaciones del conjunto de evaluación.
- $y_i$ es el valor real de GASTOFI_TOTAL para la observación i.
- $\hat{y}_i$ es el valor de GASTOFI_TOTAL predicho por el modelo.

El RMSE penaliza especialmente aquellas predicciones que se encuentran muy alejadas del valor real. Por tanto, cuanto menor sea el RMSE, mejor será el rendimiento del modelo.

### Submission format
Para cada ID presente en test.csv, se deberá proporcionar una predicción para GASTOFI_TOTAL. El fichero enviado deberá contener exactamente dos columnas:
- **ID**: identificador de la observación.
- **GASTOFI_TOTAL**: gasto total predicho por el modelo.

El fichero deberá incluir una cabecera y seguir el siguiente formato:

    ID,GASTOFI_TOTAL
    TRIP_1234567,523.42
    TRIP_2345678,847.15
    TRIP_3456789,312.80

El orden y los identificadores deberán corresponder a las observaciones proporcionadas en test.csv. Se proporciona el fichero sample_submission.csv como referencia del formato esperado.

## Data
### Dataset Description
Los datos de esta competición contienen información sobre viajes y las características de las personas que los realizan. Cada fila representa un viaje individual.

El objetivo es predecir la variable GASTOFI_TOTAL, que representa el gasto total del viaje expresado en euros.

Los datos han sido preparados para la competición eliminando identificadores originales, factores de ponderación, variables de corrección y variables que permitirían reconstruir directamente el gasto total. Las variables categóricas se presentan mediante sus modalidades descriptivas en lugar de los códigos originales.

El dataset mantiene deliberadamente valores ausentes y otras características propias de datos reales. Su tratamiento forma parte del trabajo que deberán realizar los participantes.

### Files
| File | Description | Size |
|---|---|---|
| train.csv | Conjunto de entrenamiento. Contiene las características de los viajes y la variable objetivo GASTOFI_TOTAL. Este fichero debe utilizarse para realizar el análisis exploratorio, desarrollar el preprocesamiento, construir la estrategia de validación y entrenar los modelos. | ≈4.38 MB |
| test.csv | Conjunto de test. Contiene las mismas variables predictoras que train.csv, pero no incluye GASTOFI_TOTAL. Los participantes deberán generar una predicción del gasto total para cada una de las observaciones de este fichero. | 1.08 MB |
| sample_submission.csv | Ejemplo de un fichero de submission con el formato correcto. Contiene ID (identificador único de la observación) y GASTOFI_TOTAL (predicción del gasto total en euros). Los valores incluidos son únicamente predicciones de ejemplo y no corresponden a las respuestas reales del conjunto de test. | Not listed in the Data Explorer |

Data Explorer totals: 2 files · 5.46 MB · csv · 187 columns · License: CC BY-NC 4.0.

### Columns
The page doesn't give data types. The Type column here ("cat"/"num") is an interpretation, not official. Actual dtypes are in [data-notes.md](data-notes.md).

| Column | Type | Description |
|---|---|---|
| **Identificación** | | |
| ID | id | Identificador único generado específicamente para la competición. No contiene información predictiva y no debe interpretarse como una característica del viaje. |
| **Periodo** | | |
| ANYO | num | Año de referencia del viaje. |
| MES | cat | Mes de referencia del viaje. |
| **Características y destino del viaje** | | |
| CCAADEST | cat | Comunidad Autónoma de destino. |
| PROVDEST | cat | Provincia de destino. |
| PAISDEST | cat | País de destino. |
| DESTESP | cat | Indicador relacionado con el destino del viaje. |
| MOTIV | cat | Motivo principal del viaje. |
| TIPOVIAJ | cat | Tipo de viaje. |
| NPERNOC | num | Número de pernoctaciones realizadas durante el viaje. |
| **Alojamiento** | | |
| ALOJAPRIN | cat | Tipo de alojamiento principal utilizado durante el viaje. |
| NESTR_PPAL | cat | Categoría o número de estrellas del alojamiento principal cuando corresponde. |
| **Transporte** | | |
| TRANSPRIN | cat | Medio de transporte principal utilizado. |
| LOW_COST | cat | Indica si se ha utilizado una compañía de bajo coste cuando corresponde. |
| AVE | cat | Indica la utilización de AVE cuando corresponde. |
| **Paquete turístico** | | |
| PAQUETE | cat | Indica si el viaje ha sido contratado mediante paquete turístico. |
| PAQ_TRANSP | cat | Indica si el transporte está incluido en el paquete. |
| PAQ_ALOJA | cat | Indica si el alojamiento está incluido en el paquete. |
| PAQ_COMBEB | cat | Indica si comidas o bebidas están incluidas en el paquete. |
| PAQ_ACT | cat | Indica si determinadas actividades están incluidas en el paquete. |
| **Reserva y planificación** | | |
| ANT_TRANSP | cat | Información sobre la antelación con la que se contrató el transporte. |
| RESERV_TRANSP | cat | Forma o modalidad de reserva del transporte. |
| ANT_ALOJA | cat | Información sobre la antelación con la que se contrató el alojamiento. |
| RESERV_ALOJA | cat | Forma o modalidad de reserva del alojamiento. |
| ANT_PAQ | cat | Antelación en la contratación del paquete turístico. |
| RESERV_PAQ | cat | Modalidad utilizada para reservar el paquete turístico. |
| PPAL_TRANSP_PAQ | cat | Información relativa al transporte principal cuando forma parte de un paquete. |
| PPAL_ALOJA_PAQ | cat | Información relativa al alojamiento principal cuando forma parte de un paquete. |
| **Compañía durante el viaje** (prefijo VIAJA_) | | |
| VIAJA_SOLO | cat | Viaje realizado solo. |
| VIAJA_PAREJA | cat | Viaje realizado con la pareja. |
| VIAJA_HIJOS | cat | Viaje realizado con hijos. |
| VIAJA_OTROSFAMILIARES | cat | Viaje realizado con otros familiares. |
| VIAJA_AMIGOS | cat | Viaje realizado con amigos. |
| VIAJA_COMPTRABAJO | cat | Viaje realizado con compañeros de trabajo. |
| **Actividades** | | |
| ACTI_* | cat | Las variables con el prefijo ACTI_ indican la realización de diferentes tipos de actividades durante el viaje: deporte; navegación; senderismo; aventura; cultura; visitas a ciudades; espacios rurales; parques temáticos; gastronomía; ocio; naturaleza; playa; visitas familiares; compras. Estas variables pueden contener modalidades como Sí, No o No aplicable, dependiendo de la naturaleza de la variable. |
| **Características del viajero** | | |
| EDAD | num | Edad del viajero. |
| SEXO | cat | Sexo del viajero. |
| ECIVIL | cat | Estado civil. |
| CONV | cat | Situación de convivencia en pareja. |
| NIVELEST | cat | Nivel de estudios. |
| RELAECON | cat | Relación con la actividad económica. |
| SITPROF | cat | Situación profesional. |
| PAISNAC | cat | País de nacimiento. |
| NACION | cat | Nacionalidad. |
| PAISNACIO | cat | País asociado a la nacionalidad. |
| **Residencia y hogar** | | |
| CCAA_RESIDENCIA | cat | Comunidad Autónoma de residencia. |
| TAMAMU | cat | Tamaño del municipio de residencia. |
| URBA | cat | Grado de urbanización. |
| TIPHOGAR | cat | Tipo de hogar. |
| INGR_HOG | cat | Intervalo de ingresos del hogar. |
| MIEMV | num | Número de miembros del hogar. |
| MIEMV_15MAS | num | Número de miembros de 15 años o más. |
| MIEMV_15MENOS | num | Número de miembros menores de 15 años. |
| **Otras características del viaje** | | |
| GRADO_SATISF | cat/num | Grado de satisfacción asociado al viaje. |
| FIDELIDAD_DEST | cat | Información relacionada con la fidelidad o repetición del destino. |
| BLOQUE_ETAPAS | cat | Información relativa a las etapas del viaje. |
| PAGO_ALOJA | cat | Información sobre quién asume el pago del alojamiento en los casos correspondientes. |
| PAGO_TRANS | cat | Información sobre quién asume el pago del transporte. |
| PAGO_MANUT | cat | Información sobre quién asume los gastos de manutención. |
| **Target** | | |
| GASTOFI_TOTAL | num | Variable objetivo de la competición. Representa el gasto total del viaje, expresado en euros. Está disponible únicamente en train.csv y debe ser predicha para las observaciones de test.csv. |

**Acrónimos y prefijos:** GASTOFI = Gasto final · PAQ = Paquete turístico · ALOJA = Alojamiento · TRANS = Transporte · ACTI = Actividad · ANT = Antelación · RESERV = Reserva · PPAL = Principal · CCAA = Comunidad Autónoma · NPERNOC = Número de pernoctaciones · NIVELEST = Nivel de estudios · RELAECON = Relación con la actividad económica · SITPROF = Situación profesional.

Los participantes deberán analizar el tipo, distribución y utilidad predictiva de cada variable antes de decidir cómo incorporarla a sus modelos.

## Rules
Condensed from the competition-specific rules (Spanish on the site). Official wording kept where it matters.
- **Purpose:** exclusively academic and educational. The competition is for students authorised by the teaching staff.
- **Accounts:** one Kaggle account per participant. Participating or submitting with several accounts is not allowed.
- **Teams:** individual work, or teams if the teaching staff allows it. **Maximum team size: 5 participants.** Team mergers are allowed while Kaggle allows them and before the deadline. Each participant may belong to only one team.
- **Submissions:** **at most 5 submissions per day** per participant or team. **Up to 2 final submissions** can be selected. Each must follow the `sample_submission.csv` format exactly, with columns `ID` and `GASTOFI_TOTAL`. The IDs must match `test.csv`, and the predictions must be numeric.
- **Expected work:** EDA, missing values, imputation, categorical handling, outliers, transformations, feature engineering, feature selection, training, validation, hyperparameter tuning, model comparison and prediction. There is no single correct procedure.
- **Data use:** educational use only. Any transformation of the data is allowed. **No redistribution outside the academic setting.**
- **No recovering the test answers (rule 6):** it is expressly forbidden to try to obtain the real `GASTOFI_TOTAL` values for test, directly or indirectly, from external sources. In particular you may not:
  - search for test rows in the original survey microdata;
  - use IDs or combinations of variables to link test rows to external records;
  - download the original microdata to recover the target;
  - use record linkage;
  - look up answers by hand;
  - share target values between participants or teams;
  - use any accidental leak;
  - access, or try to access, the private solution file.

  **If you discover a possible leak by accident, you must report it to the teaching staff and not use it.** Breaking this rule can lead to disqualification and academic consequences.
- **External data (rule 7):** **allowed only to enrich the predictors, and only if it is public, free and reasonably accessible to all participants.** Data whose purpose or effect is to recover the test target is forbidden. If in doubt, ask the teaching staff first.
- **Models and tools (rule 8):** any ML algorithms and libraries are allowed, for example linear, Ridge, Lasso, Elastic Net, trees, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost and ensembles. Other languages and tools are allowed when the activity permits them. AutoML doesn't exempt you from understanding, justifying and explaining your methodology.
- **Generative AI (rule 9):** **allowed as a support tool when the teaching staff permits it.** You must be able to:
  - explain the code;
  - justify the preprocessing;
  - explain the models;
  - interpret the results;
  - reproduce the solution.

  The staff may ask for an oral or practical explanation. A solution you can't explain or reproduce may not count academically.
- **Leaderboard (rule 11):** the public LB uses part of test and the private LB decides the final ranking. Validate on train rather than chasing the public LB.
- **Collaboration (rule 12):** you may collaborate only within registered teams. Between teams you may **not** share:
  - predictions;
  - submissions;
  - trained models;
  - full solution code;
  - private test information;
  - real or supposed target values.

  General discussion of ML techniques, documentation, libraries and course concepts is allowed.
- **Reproducibility (rule 13):** the staff may request your code. It must reproduce the full pipeline from the provided data: load, preprocess, train, predict and write the submission. Any manual transformations must be documented.
- **Final ranking and grading (rule 14):** the final ranking comes from the private LB. A better rank doesn't necessarily mean a better grade. Grading may also consider EDA, preprocessing, validation, model comparison, feature engineering, interpretation, code quality, reproducibility, justification and understanding.
- **Integrity and disqualification (rules 15–16):**
  - Any attempt to get a score artificially without solving the problem is forbidden.
  - The staff may review code and notebooks.
  - Grounds for disqualification: breaking the rules, multiple accounts, sharing prohibited info, using real test answers, exploiting a leak, manipulating the scoring system, or presenting a solution you can't justify.
- **Kaggle Foundational Rules:** these also apply and override the competition rules if they conflict. Key points:
  - **no hand labelling or human prediction of test data**;
  - no private sharing of code or data outside your team;
  - public sharing must go through this competition's forum or notebooks;
  - open-source code must use an OSI-approved licence that doesn't restrict commercial use;
  - ties go to whichever submission was entered first.

## Timeline
- **Start:** Tue 22 Sep 2026, 21:24 (Madrid time, CEST)
- **Close / final submission deadline:** **Thu 17 Dec 2026, 15:00 (Madrid time, CET)**
- **Entry deadline and team merger deadline:** not provided. Rule 17 says these dates are "las indicadas en la sección Timeline", but the overview shows only Start and Close.

## Host clarifications
Not provided. The Discussion tab said "No discussions found" and there were no pinned posts (as of 10 Oct 2026).

## Open questions
Status updated after inspecting the downloaded CSVs. See [data-notes.md](data-notes.md).

1. **sample_submission.csv is missing:** it's described but not in the download (only `train.csv` and `test.csv`). → *Build it from the `test.csv` IDs.*
2. **ID format doesn't match:** the example uses `TRIP_1234567`, but the real IDs are `VIAJE_000001`…`VIAJE_006034` (train) and `VIAJE_006035`… (test). → *Use the IDs exactly as they appear in test.csv.*
3. **Undocumented `GASTO_*` columns** (`GASTO_PAQ`, `GASTO_ALOJA`, `GASTO_TRANS`, `GASTO_BAREST`, `GASTO_ACT`, `GASTO_BIENDUR`, `GASTO_RESTO`). → *Checked: they are **Sí/No flags** (whether spending happened in that category), not amounts, so they can't reconstruct the total. They're present in both train and test and look like legitimate predictors. Still worth confirming with the host.*
4. **Other undocumented columns:** `MH` and `VIVSEC`, plus the exact `ACTI_*` names (e.g. ACTI_GOLF, ACTI_CAZA, ACTI_RELIGION, ACTI_CONGRESOS), which the site only summarises by theme.
5. **Test set covers a single period:** → *Checked: **train is also 100% `ANYO`=2025, `MES`=Agosto.** There's no temporal shift, so random K-fold is fine. `ANYO` and `MES` are constant and can be dropped.*
6. **Public/private split:** the percentage of test used for the public LB isn't stated.
7. **Course permissions:** teams and generative AI are allowed only "cuando así lo permita el profesorado". Confirm what your course allows.
8. **Coded categories:** the meaning of some values (e.g. GRADO_SATISF scale, ANT_* ranges, INGR_HOG brackets) isn't documented. Read them from the data. Also, `CCAA_RESIDENCIA` comes as integer codes 1–19, not labels.
