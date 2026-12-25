# AquaSense Phase 7: Explainable AI

Details: [notebook 06](../notebooks/06_model_explainability.ipynb). The model and threshold locked in
Phase 6 were not changed. Because the test data had already been used, the 2025 and Indiana results
here are descriptive.

**These methods describe what the model does. They do not show what causes contamination.**

## Main findings

1. **Turbidity drives the model,** by every measure that looks at performance.
2. **Season adds a little. Conductance and pH add nothing measurable.**
3. **Judged one at a time, temperature and season look far more important than they are.** They pull
   in opposite directions and mostly cancel.
4. **The pattern is stable in Virginia but weaker in Indiana,** where turbidity ranks samples less well.

## How much does each input matter?

Loss of precision-recall AUC on new stations and new years (mean of 12 folds). The full model
scores 0.621.

| Input | Shuffled, logistic regression | Shuffled, random forest | Removed and refitted, logistic regression |
|---|---|---|---|
| Turbidity | **0.434** | **0.395** | **0.412** |
| Season | 0.149 | 0.022 | 0.021 |
| Temperature | 0.078 | 0.020 | 0.007 |
| Dissolved oxygen | 0.049 | 0.022 | 0.004 |
| Conductance | 0.004 | 0.009 | -0.005 |
| pH | 0.001 | 0.005 | -0.002 |
| *Temperature + season + oxygen together* | *0.060* | *0.056* | *0.024* |

![Importance](figures/12_importance.png)

**Why the columns differ.** Shuffling season alone creates impossible samples, such as January dates
with July temperatures, and the model handles these badly. That overstates season (0.149). Removing
season and refitting costs only 0.021, because temperature carries much of the same information.
The refitted column is the better guide to what an input is worth.

## SHAP values

SHAP splits each prediction into a contribution per input, in log-odds. For this model the values are
exact, and a test confirms that they add up to the model's own output.

![SHAP summary](figures/13_shap_summary.png)

- Higher turbidity pushes predictions up, by as much as 6 log-odds.
- Temperature has the largest average size (1.22), just above turbidity (1.20) and season (1.02).
- This is misleading. Temperature and season contributions have a correlation of -0.88. Added
  together with oxygen, their average size is only 0.53.

A ranking based on SHAP alone would have put temperature first. The refitting test shows that it is
worth only 0.007.

**Reading the temperature effect.** The negative sign means *cooler than usual for the time of year*
raises the prediction. It does not mean cold water has more *E. coli*. Cool, rainy spells could
explain this, but rainfall was not in the data, so it is untested.

## What turbidity does to a prediction

![Turbidity effect](figures/14_turbidity_effect.png)

With other readings typical for the month, an alert starts at a turbidity of about 4 NTU in October,
5 in July, and 9 in January and April. In July the predicted probability is 12% at 5 NTU, 28% at 10
and 79% at 40.

## Are the explanations stable?

- **Across folds:** every coefficient kept its sign in all 12 folds except pH (7 of 12). The
  turbidity coefficient varied least for its size, from 1.50 to 1.72.
- **Across years:** shuffling turbidity cost 0.42 to 0.47 in 2021 to 2024 and 0.40 in 2025.
- **Across seasons:** turbidity ranks first in all four, from 0.38 in summer to 0.54 in winter.
- **Across models:** the random forest also puts turbidity far ahead of everything else.
- **In Indiana:** turbidity still ranks first, but shuffling it costs only 0.19. The model relies on it
  just as heavily (SHAP size 1.33, against 1.20 in Virginia 2025). Indiana samples are also
  cloudier (median 8.1 NTU against 4.8), which helps explain the many false alarms.

The year and season figures use the final model, which was trained on 2021 to 2024, so only the fold
and 2025 figures come from data it had not seen.

## Three predictions explained

Chosen by fixed rules, not by hand.

![Examples](figures/15_example_explanations.png)

| | Laboratory result | Predicted | Main reasons |
|---|---|---|---|
| Caught (middle score) | 581 | 46% | Late summer; turbidity of 7 adds only a little |
| Missed (highest *E. coli*) | 6,294 | 6% | Only 6.5 NTU, in March, when the model expects less |
| False alarm (highest score) | 211 | 87% | Turbidity of 98 NTU |

The missed sample was about 15 times the limit, and nothing in its readings warned the model. The
false alarm also has an unusual oxygen reading (0.71 mg/L in water at 3.9 °C), which may be a
measurement error. It was kept, because the cleaning rules were fixed before testing.

## What this means for the dashboard

- Show temperature, season and oxygen as **one combined contribution**, so that users are not misled.
- Call contributions "what moved this prediction", never "causes".
- Warn that a low prediction in clear water is weak evidence, since that is where the model misses most.

## Limits

- SHAP treats inputs as independent, which they are not. Grouping reduces this problem but does not
  remove it.
- Oxygen saturation is counted with oxygen, although it is calculated from temperature as well.
- Refitting was done for logistic regression only.
