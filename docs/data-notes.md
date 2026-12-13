# Data notes

These are facts checked against the downloaded CSVs in `data/raw/` on 10 Oct 2026. They complement [competition.md](competition.md), which holds what the Kaggle site says.

## Files
| File | Rows | Columns | Notes |
|---|---|---|---|
| `data/raw/train.csv` | 6,034 | 94 | 93 predictors + `GASTOFI_TOTAL` |
| `data/raw/test.csv` | 1,509 | 93 | same columns and order as train, minus the target |
| `sample_submission.csv` | — | — | **not in the download**; build it from `test.csv` IDs |

- Encoding: **UTF-8** (accents such as `Sí`, `Andalucía`). On Windows, set `PYTHONIOENCODING=utf-8` if the console shows `S�`.
- IDs: `VIAJE_000001`…`VIAJE_006034` (train), `VIAJE_006035`… (test). No overlap. The ID is not a feature.
- Dtypes as loaded by pandas: 84 string, 8 int64, 2 float64.

## Target: `GASTOFI_TOTAL` (euros)
| count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|
| 6034 | 508.7 | 558.1 | 13.95 | 156.4 | 346.3 | 662.0 | 6058.1 |

- The target is strongly right-skewed (skew ≈ 3.2). `log1p` brings that to about −0.08, so a log-target model is a natural option. **The metric is RMSE on the raw scale**, so evaluate after `expm1` and keep in mind that the large trips dominate the error.
- `NPERNOC` (nights) has a correlation of about 0.44 with the target, making it the most obvious single predictor.

## Constant columns
`ANYO` = 2025 and `MES` = `Agosto` in **both** train and test. They carry no information and can be dropped. Because of this there's no temporal shift, and random (or stratified-by-target-bin) K-fold is appropriate.

## Column groups and missingness (train % / test %)
| Group | Columns | Missing | Notes |
|---|---|---|---|
| Destination / trip | `CCAADEST`(20), `PROVDEST`(53), `PAISDEST`(5), `DESTESP`, `MOTIV`(16), `TIPOVIAJ`(7), `NPERNOC` | 0 | `PROVDEST` has high cardinality |
| Company | `VIAJA_*` (6) | 1.8 / 1.7 | Sí/No |
| Accommodation | `ALOJAPRIN`(14) | 0 | |
| | `NESTR_PPAL` | 79 / 81 | Only applies to hotels. "Missing" means not applicable, and it includes a `No sabe` level |
| Transport | `TRANSPRIN`(12) | 0 | |
| | `LOW_COST`, `AVE` | 88 / 96 | Only applies to plane or train trips |
| Package | `PAQUETE` | 1.8 | Sí/No/No sabe |
| | `PAQ_*`, `PPAL_*_PAQ`, `ANT_PAQ`, `RESERV_PAQ` | ≈ 97 | Only filled when `PAQUETE` = Sí |
| Booking | `ANT_TRANSP`, `RESERV_TRANSP` | 79 / 81 | Structural |
| | `ANT_ALOJA`, `RESERV_ALOJA` | 60 / 62 | Structural |
| Who pays | `PAGO_ALOJA`, `PAGO_TRANS`, `PAGO_MANUT` | ≈ 97 | Business trips only |
| Spending flags | `GASTO_PAQ`, `GASTO_ALOJA`, `GASTO_TRANS`, `GASTO_BAREST`, `GASTO_ACT`, `GASTO_BIENDUR`, `GASTO_RESTO` | 0 (PAQ 1.8) | **Sí/No flags, not amounts.** These are legitimate predictors and not a leak, but they're undocumented, so confirm with the host |
| Activities | `ACTI_*` (26) | 5.4 | Sí/No |
| Satisfaction | `GRADO_SATISF` (0–10), `FIDELIDAD_DEST` | 36.6 / 36.5 | |
| Household | `MIEMV`, `MIEMV_15MAS`, `MIEMV_15MENOS`, `MH`(10), `TIPHOGAR`, `VIVSEC`, `INGR_HOG`(7) | 0 | `MH` and `VIVSEC` are undocumented. `INGR_HOG` is an ordinal income bracket |
| Traveller | `SEXO`, `EDAD`, `ECIVIL`, `CONV`, `PAISNAC`, `NACION`, `PAISNACIO` | 0 | |
| | `NIVELEST`, `RELAECON` | 0.5 | |
| | `SITPROF` | 32 | Only applies to employed travellers |
| Residence | `CCAA_RESIDENCIA` | 0 | **Integer codes 1–19**, not labels. Treat as categorical |
| | `TAMAMU`(5), `URBA`(3) | 0 | Ordinal |

The missingness pattern is nearly identical between train and test. The "only applies to…" notes in the table are inferred from the missing rates and haven't been checked yet. Confirm them in the EDA with crosstabs, e.g. `NESTR_PPAL` × `ALOJAPRIN`.

**Most missing values are structural.** They mean "not applicable", for example star rating when the trip wasn't in a hotel. Encode them as their own category, such as `"NA"` or `"No aplica"`, rather than imputing a mode.

## Repeated rows (verified with teaching staff: allowed, grouped CV required)
- Checked 13 Oct 2026: train has 260 groups of rows that are identical in all 92 predictors (683 rows). In 259 of them the target is identical to the cent.
- **179 test rows (11.9%) are identical to a train row** in all predictors. This was confirmed with two methods (`merge` and a pasted key). Test also has 33 rows repeated within test.
- Checked 12–13 Dec 2026: relaxing only `TIPOVIAJ` (89 non-constant predictors, keeping all 7 categorical levels distinct on person+trip) adds +37 recurring-trip matches in test (`216 / 1509 = 14.31%` total). Hashing the 17 respondent/household columns (`SEXO`, `EDAD`, `CCAA_RESIDENCIA`, `TAMAMU`, `URBA`, `PAISNAC`, `NACION`, `PAISNACIO`, `ECIVIL`, `CONV`, `NIVELEST`, `RELAECON`, `SITPROF`, `TIPHOGAR`, `MH`, `VIVSEC`, `INGR_HOG`) matches `695 / 1509` (`46.1%`) test rows sharing a respondent fingerprint with train, and `225 / 1509` test rows matching train on `person(17) + trip_core(8)` (`PAISDEST`, `CCAADEST`, `PROVDEST`, `NPERNOC`, `ALOJAPRIN`, `TRANSPRIN`, `PAQUETE`, `MIEMV`).
- Even though the instructor confirmed exploiting repeated survey entries is permitted, we keep **strict grouped K-fold CV (`make_groups`)** for all model development and verify with an 89-column (`no-TIPOVIAJ`) grouped check, saving generalized raw predictions separately from any optional `--exact-match-knn` output.

## Data quirks
- `RESERV_TRANSP` contains a typo straight from the source: `"travñes"` instead of `"través"`. It's harmless, but don't "fix" it in only one dataset.
- Ordinal categories that should be mapped to numbers: `INGR_HOG`, `TAMAMU`, `URBA`, `NIVELEST`, `ANT_*` (lead-time ranges) and `NESTR_PPAL`.
