# AquaSense Phase 5: Model Training

Virginia, 2021 to 2024. The 2025 and Indiana test sets have not been used. Details:
[notebook 04](../notebooks/04_model_training.ipynb).

## Method

- **Validation:** 12 folds (4 years by 3 station groups). Each test fold has stations and a year
  that training never saw. See [Phase 4](phase4_preprocessing.md) for why both are needed.
- **Tuning:** random search on inner folds built the same way, using only the outer training part.
- **Metric:** precision-recall AUC (PR-AUC). No skill scores about 0.17 to 0.18.

## Results

Mean PR-AUC over 12 folds.

| Model | Core, default | Core, tuned | Turbidity, default | Turbidity, tuned |
|---|---|---|---|---|
| Logistic regression | 0.224 | 0.222 | **0.621** | 0.617 |
| Random forest | 0.249 | **0.277** | 0.584 | 0.614 |
| SVM | 0.229 | 0.220 | 0.594 | 0.611 |
| Gradient boosting | 0.263 | 0.271 | 0.596 | 0.610 |
| KNN | 0.228 | 0.276 | 0.476 | 0.607 |
| Decision tree | 0.187 | 0.241 | 0.278 | 0.555 |
| *Season only* | 0.210 | | 0.217 | |
| *Turbidity only* | | | 0.599 | |

The core and turbidity columns use different rows. Phase 6 compares them on the same rows.

![Model comparison](figures/08_model_comparison_cv.png)

## Findings

**1. Turbidity does most of the work.** A logistic regression on turbidity alone scores 0.599. The
best full model scores 0.621.

**2. The other readings add a small gain.** Default logistic regression beats turbidity alone by
0.022 (95% interval 0.010 to 0.035; better in 10 of 12 folds).

**3. With turbidity, a simple model is enough.** Logistic regression has the highest mean, and the
tuned random forest, SVM, gradient boosting and KNN are all within 0.015 of it. Folds vary by about
0.07, so this is not a meaningful ranking.

**4. Core readings alone are weak.** The best models reach about 0.28 against 0.21 for season alone.
The gain is consistent (random forest: 0.066, interval 0.053 to 0.082) but too small for practical
screening. Tree models and KNN beat logistic regression here, which fits the curved relationships
seen in Phase 3.

**5. Tuning matters for some models.** It greatly helps the decision tree and KNN, helps the random
forest a little, and does nothing for logistic regression.

## Limits

- Intervals resample stations. They do not cover year-to-year variation, which four years are too
  few to estimate.
- Several models were compared with the baseline, so borderline intervals deserve caution.
- The search was small (8 to 15 settings per model) to suit a two-core laptop. The SVM was tuned on
  a third of the training stations, then refitted on all of them.
- "Gradient boosting" is scikit-learn's histogram version.
- Scores rank samples. No alert threshold has been chosen, so these results do not yet say how many
  exceedances would be missed.

## Reproduce

```
python -m src.leakage_check
python -m src.train        # tens of minutes on two cores; safe to stop and rerun
python -m src.evaluate
```
