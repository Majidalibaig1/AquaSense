# AquaSense Phase 6: Model Comparison and Validation

Details: [notebook 05](../notebooks/05_model_evaluation.ipynb). Order of work: experiments on
development data, then the model and alert threshold were locked in
[final_choice.json](results/final_choice.json), then the 2025 and Indiana tests were run once.
Nothing was changed afterwards.

## Final model

Logistic regression on temperature, pH, dissolved oxygen (with percent saturation), conductance,
season and turbidity. An alert is raised at a predicted probability of 0.1207 or more.

The rule was set in Phase 1: catch at least 80% of exceedances on held-out development data, then
prefer the highest precision, and the simpler model if they are close. Logistic regression reached
35.2% precision and the tuned random forest 35.1%.

## Test results

| | Development (held out) | Virginia 2025 | Indiana |
|---|---|---|---|
| Samples | 6,748 | 1,371 | 8,049 |
| Share above 410 | 17.0% | 16.8% | 29.4% |
| PR-AUC (no skill = share above 410) | 0.621 | 0.564 (0.488 to 0.636) | 0.485 (0.448 to 0.518) |
| ROC-AUC | 0.836 | 0.788 | 0.650 |
| Recall: exceedances caught | 80.0% | **74.0%** (67.9 to 80.5) | 82.1% (78.7 to 85.0) |
| Precision: alerts that were right | 35.2% | **30.9%** (26.1 to 35.3) | 32.5% (29.6 to 35.6) |
| False alarms among clean samples | 30.2% | 33.6% | **70.7%** |
| Samples raising an alert | 38.7% | 40.4% | 74.1% |

Brackets are 95% intervals that resample stations. Development AUC values are fold means.

![Precision, recall and calibration](figures/09_final_performance.png)

**Virginia 2025.** The model missed the 80% recall target, catching 171 of 231 exceedances. It is
well calibrated: it predicted 16.8% on average, and 16.8% occurred. About two of every three alerts
were false.

**Indiana.** The model does not transfer as it stands. High recall comes only from alerting on
three quarters of all samples, and probabilities are badly calibrated: even samples given about 3%
exceeded 410 about 20% of the time. Using complete rows only gives the same picture (PR-AUC 0.494).
Results are similar for cfu (0.513) and MPN (0.481) samples, whose exceedance rates differ.

**Against turbidity alone.** The gain is 0.021 in 2025 (-0.001 to 0.043) and 0.004 in Indiana
(-0.006 to 0.012). Neither clearly differs from zero, so the extra readings add little.

**Without turbidity.** The core-only random forest scores 0.309 in 2025 (no skill 0.164) and
alerts on 57% of samples. It is not useful for screening.

**New stations in 2025.** Only 38 samples have turbidity, with 3 exceedances. No conclusion is
possible.

## Experiments (development data)

Change in PR-AUC from the final model's 0.621, on identical rows and folds.

| Experiment | Change | 95% interval |
|---|---|---|
| **E3** Remove turbidity | -0.412 | -0.437 to -0.373 |
| **E3** Turbidity only | -0.022 | -0.035 to -0.010 |
| **E3** Random forest, same inputs | -0.009 | -0.020 to 0.004 |
| **E4** Select best 2 / 4 / 6 inputs | -0.018 / -0.009 / -0.004 | |
| **E5** Class weighting | 0.000 | -0.003 to 0.002 |
| **E6** No log transform | -0.017 | -0.026 to -0.010 |
| **E6** No oxygen saturation | -0.003 | -0.007 to 0.001 |
| **E6** Delete outliers from training | -0.003 | -0.007 to 0.001 |
| **E6** Add brackish stations | +0.004 | 0.000 to 0.007 |
| **E6** Missing-value flags | 0.000 | -0.002 to 0.002 |

- **E4:** feature selection does not help.
- **E5:** class weighting leaves the ranking unchanged but harms calibration: it predicts 38% on
  average when 17% exceed. Moving the alert threshold is the better tool.
- **E6:** deleting outliers makes almost no difference to this model. Phase 3 suggested it would
  hurt; that expectation was not confirmed.
- **E2:** holding out whole river basins and the year gives 0.609, so results do not depend on
  neighbouring stations. The effect of weaker validation is in [Phase 4](phase4_preprocessing.md).
- **E8:** using the stricter 320 limit gives 0.626, with 21% above the limit.
- **Exploratory:** on the 2,769 rows with full chemistry, adding solids, nitrate, chloride and
  sulfate raises PR-AUC from 0.683 to 0.718 (gain 0.008 to 0.052). These need laboratory work, so
  they lose the speed advantage.

## Which errors does it make?

![Alerts by laboratory result](figures/11_alerts_by_ecoli_level.png)

- **Very high results are usually caught.** In 2025, 92% of samples above 2,000 raised an alert.
- **Clear water is the blind spot.** In 2025, at a turbidity of 3 or less, 5.9% of samples exceeded
  410 and the model caught 7% of those. Contamination without cloudiness is close to invisible to it.
- **Above 30, alerts are dependable.** 79% of those samples exceeded 410.
- **Between 6 and 30 most false alarms arise.** Precision there is 22% to 33%.
- **Autumn 2025 was weakest,** with recall of 52% from few cases (29 exceedances).
- Samples just under 410 often raise an alert (56%), as expected when the cutoff is sharp and
  *E. coli* counts are noisy.

## Answers to the research questions

1. **Best algorithm?** With turbidity, none is clearly best; logistic regression is chosen because
   it matches the others and is simplest.
2. **Which parameters matter?** Turbidity, by a wide margin. Phase 7 examines this in detail.
3. **Do extra inputs or feature selection help?** Turbidity is essential, the rest add little, and
   selection does not help.
4. **Class imbalance?** Weighting does not improve ranking. The threshold sets the trade-off.
5. **How much does weak validation flatter?** For core readings, PR-AUC falls from 0.38 to 0.26 when
   stations and years are both new. With turbidity it falls from 0.64 to 0.60.

## What the model can and cannot support

It could help decide **which Virginia stream samples to test first**. It cannot replace a laboratory
test, clear a site as safe, or be used in another state without local data. In 2025 it missed about
one in four exceedances.

## Limits

- One test year cannot show how much performance varies between years.
- The test years include stations already used in development. That matches real monitoring but does
  not test new places.
- Rainfall and streamflow are not included and may explain part of the missing skill.
- The sensitivity checks were run after the main comparison and are descriptive.
