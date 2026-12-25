# AquaSense Phase 4: Feature Engineering and Preprocessing

Code: [feature_engineering.py](../src/feature_engineering.py). Output:
[notebook 03](../notebooks/03_data_preprocessing.ipynb). No model results are reported here.

## Feature sets

| Set | Inputs | Development rows | Use |
|---|---|---|---|
| Core | Temperature, pH, dissolved oxygen, conductance, season | 16,537 | Main model where turbidity is absent |
| Turbidity | Core plus turbidity | 6,748 | Main comparison |
| Chemistry | Turbidity plus suspended solids, nitrate, chloride, sulfate | 2,769 | Exploratory only |

- Rows without any core reading are dropped (188 in Virginia's development years).
- The extra readings that define a set are never imputed.
- Hardness is left out: it nearly duplicates conductance and Indiana does not report it.
- Station, coordinates and anything derived from *E. coli* are excluded.

## Splits

| Split | Core rows | Turbidity rows | Purpose |
|---|---|---|---|
| Development, 2021 to 2024 | 16,537 | 6,748 | All tuning and model choice |
| Virginia 2025 | 4,292 | 1,371 | Final test, used once |
| Virginia 2025, new stations | 1,762 | 38 | Stricter final test |
| Indiana | 18,804 | 8,049 | External test |

**Corrected in Phase 5.** This phase first planned five folds grouped by station only. Early
training scores looked too good, and a check showed why: a wet day raises *E. coli* at many
stations at once, so a model can recognise the date from other stations. Default gradient boosting,
scored on the same test sets with the same training size (precision-recall AUC, no skill about
0.17 to 0.18):

| Test rows are | Core | Turbidity |
|---|---|---|
| Random rows | 0.383 | 0.635 |
| New stations, dates shared with training | 0.389 | 0.636 |
| Known stations, new year | 0.274 | 0.602 |
| **New stations and new year** | **0.263** | **0.596** |

Shared dates, not shared stations, cause most of the inflation. All performance is therefore
measured on 12 folds (4 years by 3 station groups) where both the stations and the year are new.
Reproduce with `python -m src.leakage_check`.

## Pipeline

1. **Oxygen saturation.** Oxygen is also expressed as a percentage of what the water can hold at
   that temperature (Benson and Krause equation, sea-level pressure). Its rank correlation with
   temperature falls from -0.82 to -0.25, so it adds information that temperature does not carry.
2. **Log transform** of conductance, turbidity and chemistry. Turbidity skew falls from 11.3 to 1.2.
3. **Imputation** with the training median. About 2% of development rows need it.
4. **Standardisation** with the training mean and spread.
5. **Optional feature selection** by mutual information, fitted inside each fold.

## Change from the Phase 1 design

Missing-value indicators are off by default. Which readings are missing reflects how an agency
works, not the water: Virginia lacks conductance in about 1% of rows and Indiana in about 25%. A
model could learn a pattern that fails elsewhere. The option remains for a sensitivity check.

## Checks

Automated tests confirm that:

- no station or year is shared between a training and test fold;
- medians come from training rows only, and extreme test rows do not change other rows;
- no *E. coli*, station or location column is an input;
- the oxygen equation matches published values at 0, 10, 20 and 30 °C;
- output has no gaps, and feature selection happens inside the pipeline.

## Limits to carry forward

- **New stations with turbidity in 2025: only 38 rows.** That score would be unreliable, so
  evidence for the turbidity model on new stations must come from cross-validation and
  Indiana. The core model has 1,762 such rows.
- **Indiana with turbidity: only 60% of rows are complete.** Missing conductance would be filled
  with Virginia's much lower median. Report Indiana on complete rows as well as all rows.
- **Nearby stations may still resemble each other.** Phase 6 should add a check grouped by river
  basin (`huc8`).
- Oxygen saturation ignores altitude, so it reads slightly low at mountain stations.
