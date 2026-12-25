# AquaSense Phase 3: Exploratory Analysis

Freshwater stations, 2021 to 2024. The 2025 test year was held back from this analysis. (Phase 2
did report its row counts, missing values and exceedance rate.) All figures and tables come from
[the notebook](../notebooks/02_exploratory_analysis.ipynb).

| | Virginia | Indiana |
|---|---|---|
| Station-days | 16,725 | 16,275 |
| Stations | 1,163 | 738 |
| Above 410 per 100 mL | 17.6% | 37.0% |

## Findings

**1. Turbidity is the strongest signal.** In Virginia, exceedance rises from 3% in the clearest
tenth of samples to 68% in the most turbid tenth. Suspended solids behave the same way and largely
repeat the same information (rank correlation 0.84).

**2. The four core readings are weak on their own.** Their rank correlations with *E. coli* are
between -0.17 and 0.09. Temperature is curved: exceedance peaks at 25% near 21 °C and falls to 11%
in the warmest tenth. Expect modest performance from core-only models.

![Exceedance across tenths of each parameter](figures/05_parameter_relationships.png)

**3. Outliers are signal, not noise.** Of 152 unusually high turbidity readings in Virginia, 95%
exceeded 410. For suspended solids it is 90% of 228. Outliers are therefore kept, and only
impossible values are removed.

**4. Stations differ persistently.** The intraclass correlation of log *E. coli* is 0.31 in
Virginia and 0.20 in Indiana. Random splitting would leak station identity, so validation will be
grouped by station.

**5. Season matters, but the calendar is not enough.** Virginia ranges from 10% in March to 26% in
September. December ranges from 3% (2021) to 37% (2023). Rainfall before sampling is a plausible
reason but was not tested.

![Monthly exceedance](figures/04_monthly_exceedance.png)

**6. Indiana is a different setting.** Median conductance is 683 µS/cm against 138 in Virginia, and
turbidity is a weaker guide there: the clearest tenth still exceeds 23% of the time. Transfer will
probably be poor without recalibration.

**7. Missing data are not equally harmless.** Virginia's exceedance rate is similar with and
without turbidity (17.0% and 18.0%). Indiana's is not (29.3% and 43.0%).

## Cleaning decisions

| Issue | Evidence | Action |
|---|---|---|
| Brackish coastal stations | 13 of 14 lie near Virginia Beach, with median conductance above 2,000 µS/cm | Flagged; 334 rows (all years) left out of the main analysis |
| Impossible pH | One value of 12.60 equals that day's temperature | Outside 2 to 12 set to missing |
| Acidic site (pH near 3) | Repeats across years at one station | Kept |
| Conductance below 5 µS/cm | Mostly Indiana; probably mislabelled mS/cm | Set to missing |
| High turbidity, solids, conductance | Strongly linked to exceedance, or road salt | Kept |

Virginia's regulations use *E. coli* for fresh water and enterococci for transition and salt water,
with boundaries set by map (9VAC25-260-140 and -170). The conductance rule here is a scope choice,
not a legal classification.

## Consequences for modelling

1. Log-transform conductance, turbidity, solids, hardness, chloride, sulfate and nitrate.
2. Compare the core set with core plus turbidity on the same rows (experiment E3).
3. Use turbidity as the single-variable baseline.
4. Leave hardness out: it duplicates conductance and Indiana does not report it.
5. Treat chloride, sulfate and nitrate as exploratory: 76% to 78% are missing in Virginia.
6. Group every split by station. (Phase 5 showed the year must be held out as well.)
7. Later, test whether including brackish stations changes the conclusions.

These are associations. They do not show that turbidity causes contamination; both can follow from
runoff.
