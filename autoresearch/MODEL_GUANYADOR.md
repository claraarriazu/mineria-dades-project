# Model KNN guanyador: com funciona i per què

*Actualitzat el 30/10/2026. Diari complet de proves (en anglès): [NOTES.md](NOTES.md).*

## Resum

El model final és un **KNN de dues etapes amb distància apresa**. Baixa l'RMSE de validació de **369,55 € a 182,43 €** (mitjana de 3 llavors; −51 %). Continua sent un KNN: la predicció és sempre una mitjana ponderada de viatges veïns.

- **Codi:** `autoresearch/train.py`, commit `9f9fc11`.
- **Validació:** 5-fold agrupat, repetit 3 vegades, sobre el 80 % del train. El 20 % restant és un conjunt reservat que encara no s'ha mirat.
- **Kaggle públic:** el millor resultat és 188,04 € (commit `ac8af8f`). El model final treu 190,61 €.
- **Temps:** uns 7 minuts (429 s) a la GPU (RTX 3060) per a tota la validació creuada.

## La combinació guanyadora, pas a pas

Són set peces, totes dins de `fit_predict`. S'ajusten només amb el train de cada fold, així que no hi ha fuita.

1. **Treure duplicats del train.** Els registres idèntics del mateix viatge ocuparien diverses places de veí; en guardem un. No hi ha cap cas especial del tipus "distància 0 → copia el target".
2. **Objectiu per nit.** Es prediu `despesa / (NPERNOC + 10)` i després es multiplica per `NPERNOC + 10` del viatge consultat. Representa un cost fix (el transport, que val unes 10 nits) més un cost per nit. Així un viatge de 2 nits pot aprofitar veïns de 7 nits.
3. **Variables noves.** `N_GASTO` i `N_ACTI` compten quantes categories de despesa i quantes activitats tenen "Sí". `NOCHES_BANDA` és la durada en trams (0, 1, 2, 3, 4–5, 6–7, 8–10, 11–14, 15–21 i més de 21 nits), tractada com a categòrica.
4. **VDM, el vincle amb Naive Bayes (classe 8).** Cada categòrica es substitueix pel seu perfil `P(tram de despesa | nivell)`. Es fan servir 20 trams per quantils de la despesa per nit, amb correcció de Laplace (+1). Dos nivells queden a prop si prediuen despeses semblants (per exemple, hotel i apartament llogat). Una columna sense relació amb la despesa queda gairebé constant i deixa de comptar. Les numèriques s'estandarditzen.
5. **Distància apresa (estil NCA).** Hi ha un pes positiu per cada columna original. S'aprèn amb Adam (800 passos), minimitzant l'error en euros d'un KNN "suau" que deixa fora el propi viatge. És el model qui decideix quines variables importen per definir "viatge semblant".
6. **Nucli gaussià sobre els k = 20 veïns.** Els veïns més propers pesen més: `w = exp(−(d² − d₁²) / (4·T))`. El pes està acotat, per tant un duplicat no rep pes infinit.
7. **Segona etapa: reforç (boosting) amb KNN.** Per a cada viatge del train es calcula l'error de la primera etapa, deixant-lo fora del càlcul. Una segona distància apresa busca els 30 viatges que comparteixen aquest error, i se'n suma la mitjana a la predicció. És la idea del *gradient boosting*, però amb KNN en lloc d'arbres.

**Promig de models (bagging):** tot el procés es repeteix amb 9 llavors i es fa la mitjana de les 9 prediccions. Cada llavor fa servir mini-lots diferents per aprendre la distància. Això suavitza el soroll de la distància apresa.

| Paràmetre | Valor | Per què |
| --- | --- | --- |
| `K` (etapa 1) | 20 | Més veïns redueixen la variància; el nucli ja descompta els llunyans |
| `K_RESID` (etapa 2) | 30 | Els errors són sorollosos, cal fer la mitjana de més veïns |
| `NIGHT_OFFSET` | 10 | Millor que +1: el transport és un cost fix gran |
| `VDM_BINS` / `LAPLACE` | 20 / 1 | Perfils prou fins, nivells rars suavitzats |
| `VDM_SCALE` | 2 | Fa un bloc VDM comparable a un bloc de dummies 0/1 |
| `N_METRICS` | 9 | Guany petit però estable a partir de 6 |
| `TEMPERATURE_SCALE` | 0,08 | Nucli prou estret perquè els veïns propers dominin |

## D'on ve la millora

RMSE de validació creuada (llavor 0), per grups de millores en ordre cronològic:

| Pas | RMSE després (€) | Guany (€) |
| --- | --- | --- |
| KNN de partida | 369,55 | – |
| Objectiu per nit (+1) | 348,30 | −21,3 |
| Escala, k i pes de NPERNOC | 235,50 | −112,8 |
| Distància apresa | 220,10 | −15,4 |
| VDM (Naive Bayes) | 210,65 | −9,5 |
| Desplaçament de nits = 10 | 200,34 | −10,3 |
| Temperatura i 800 passos | 194,00 | −6,3 |
| Nucli, promig de models, comptadors | 187,61 | −6,4 |
| Trams de nits, sense duplicats, 9 models | 185,96 | −1,7 |
| Segona etapa (reforç), k = 20 | **182,46** | −3,5 |

El salt més gran (−113 €) ve de posar totes les variables a la mateixa escala i triar bé k. El KNN de partida deixava que unes poques columnes dominessin la distància. Després, cada idea estructural (distància apresa, VDM, desplaçament de nits) treu entre 10 i 15 €. La resta són ajustos de pocs euros.

## Què no va funcionar

De 99 proves registrades, 27 es van quedar; la resta no millorava o empitjorava.

| Idea | Resultat (RMSE validació) | Per què no |
| --- | --- | --- |
| Naive Bayes com a predictor | ~265 € | Suposa que les variables són independents. Serveix per construir la distància (VDM), no per predir. Barrejat amb el KNN guanyava 1,9 €, dins del soroll (branca `autoresearch/nb-test`) |
| Promig de models amb columnes a l'atzar | 187,5 / 219,4 / 189,5 segons la llavor | El "guany" era sort d'una llavor; es va revertir |
| Treure 15 variables demogràfiques | 2,5 € pitjor | Cadascuna pesa poc, però juntes ajuden |
| Regressió lineal local sobre els veïns | pitjor | Massa variància amb 20 veïns |
| Interaccions, rangs ordinals, pèrdua de Huber, codificació que deixa fora la pròpia fila | sense millora | Afegeixen paràmetres sense informació nova |

**Lliçó de mètode:** entre llavors, el resultat varia uns ±0,5–1 €. Per això, abans d'acceptar un guany de menys d'1 €, el vam confirmar amb 3 llavors.

## Interpretació: què mira la distància

Aquesta és la part de la distància apresa que aporta cada variable (pes après × variància de la columna). És la mitjana de tots els ajustos, mesurada amb la versió de 186,78 €.

| Variable | Significat | Part de la distància |
| --- | --- | --- |
| ALOJAPRIN | tipus d'allotjament | 11,7 % |
| NOCHES_BANDA | tram de durada | 8,8 % |
| PROVDEST | província de destí | 7,4 % |
| NPERNOC | nits | 7,2 % |
| PAISDEST | país de destí | 6,8 % |
| TRANSPRIN | transport principal | 6,3 % |
| TIPOVIAJ | tipus de viatge | 5,6 % |
| CCAADEST | comunitat de destí | 5,1 % |
| CCAA_RESIDENCIA | comunitat de residència | 5,1 % |
| NESTR_PPAL | estrelles de l'hotel | 3,6 % |
| N_GASTO | nombre de categories de despesa | 3,4 % |
| GASTO_ALOJA | ha pagat allotjament | 2,5 % |

Dos viatges són "semblants" sobretot si comparteixen tipus d'allotjament, durada i destí (47 % entre les sis variables), i després transport. Té sentit: l'allotjament i el transport són les despeses grans, i la durada multiplica les despeses diàries. Les variables demogràfiques (edat, sexe, llar) pesen poc una per una, però si les traiem el model empitjora 2,5 €.

## Validació, riscos i passos pendents

La validació creuada surt uns 6–8 € més optimista que el Kaggle públic, perquè hem ajustat molts paràmetres sobre els mateixos folds.

| Commit | RMSE validació | RMSE Kaggle públic |
| --- | --- | --- |
| `9f9fc11` (final) | 182,46 | 190,61 |
| `a251c06` | 182,65 | 192,17 |
| `ac8af8f` | 184,64 | **188,04** |
| `1b83f98` | 186,78 | 194,96 |
| `0f0931d` | 189,34 | 195,42 |
| `4dbec06` | 192,34 | 206,47 |
| model 1 (notebook R) | – | 281,75 |

Les darreres versions milloren la validació però no el Kaggle públic. Pot ser soroll, perquè la part pública és petita i la dominen uns quants viatges molt cars. També pot ser sobreajust a la validació creuada. No hem ajustat res mirant el Kaggle (regla 11).

**Possible fuita (cal avisar el professorat):** el train té 683 files en 260 grups de registres idèntics, i 259 dels 260 grups tenen la mateixa despesa. El model no ho aprofita: no hi ha cap cas especial per a la distància 0, i el CV agrupat posa sempre les còpies al mateix fold.

- [ ] Executar `uv run autoresearch/train.py --lockbox` amb `9f9fc11` i amb `ac8af8f`, i triar amb aquest resultat
- [ ] Triar les 2 seleccions finals a Kaggle (suggeriment: una de cada)
- [ ] Comunicar els duplicats al professorat
