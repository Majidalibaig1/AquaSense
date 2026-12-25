# AquaSense: Explainable Machine Learning for Screening Stream Samples for *E. coli*

**Author:** Majid Ali Baig  
**Program:** BS Computer Science  
**University:** University of Management and Technology, Lahore  
**Date:** December 2026

## Abstract

Laboratory tests for *Escherichia coli* take about a day, while field meters give turbidity,
temperature, pH, dissolved oxygen and conductance within minutes. This study asks whether such
readings can classify whether a stream sample exceeds 410 *E. coli* per 100 mL, a value taken from US
recreational water criteria. Using public monitoring records from Virginia (2021 to 2024), six
algorithms were compared on stations and years absent from training. With turbidity, five of the six
performed alike, and logistic regression was chosen as the simplest (precision-recall AUC 0.621; no
skill 0.170). Without turbidity, its score fell to 0.209. The model and alert threshold were then
locked and tested once. On Virginia 2025 data it caught 74% of exceedances, below the 80% target, with
31% precision. In Indiana it raised alerts on 74% of samples and its probabilities were wrong, so it
did not transfer. Turbidity dominated under every performance-based measure, while SHAP values alone
overstated temperature because its effect largely cancels against season. Sharing sampling dates
between training and test data inflated scores without turbidity by almost half. The model may help
decide which Virginia samples to test first. It cannot show that water is safe.

## 1. Introduction

*E. coli* is used as an indicator of fecal contamination in fresh water [1]. The standard culture
method incubates a sample for about 24 hours [3], so results arrive after people may already have been
exposed. Turbidity, temperature, pH, dissolved oxygen and conductance can be read on site. If they
carry enough information, they could help an agency choose which samples to analyse first.

Machine learning studies of water quality face two common risks. The first is a label that is computed
from the inputs, as when a model is trained to reproduce a water quality index from the parameters in
its formula. The second is leakage, where information from the test data reaches the model and inflates
its score, a widespread problem in applied machine learning [10]. This study uses a separately measured
laboratory result as its label and tests models on stations and years they have not seen.

## 2. Problem Statement

**Task.** Given field readings from one station on one date, estimate the probability that the measured
*E. coli* result exceeds 410 per 100 mL.

**Origin of the threshold.** EPA's 2012 criteria recommend a geometric mean of 126 and a statistical
threshold value of 410 per 100 mL, which no more than 10% of samples should exceed [1]. Virginia
applies the same two values to fresh water, over periods of up to 90 days [2].

**What the label does not mean.** Regulators apply these values to a set of samples. Here 410 is applied
to single samples as a research label, so an exceedance is **not** a violation. The criteria concern
recreational contact, **not drinking water**, and a sample below 410 is not proof of safety.

## 3. Objectives

1. Build a reproducible dataset from public records, with a measured label.
2. Compare six algorithms fairly under validation that prevents leakage.
3. Test the chosen model once on a later year and on another state.
4. Explain what the model relies on, and check whether the explanation is stable.
5. Present the results, with their limits, in an interactive dashboard.

## 4. Research Questions

1. Which algorithm best identifies exceedances at new stations in new years?
2. Which readings contribute most, and is this stable across subsets?
3. Do turbidity, other chemistry or feature selection improve on four basic readings?
4. How do class weighting and the alert threshold change the balance of errors?
5. How much does weaker validation overstate performance?

## 5. Literature Review

This is a focused review, not a systematic search, so no claim of novelty is made. I read reference [8]
in full. For [6] and [7] I read the published abstracts, and for [9] only a short summary.

**Predicting *E. coli* from field data.** Francy et al. [6] developed models for Great Lakes beaches
using linear regression and partial least squares. The variables chosen most often included turbidity,
day of the year, wave height and earlier rainfall. In an independent year, 24 of 42 models gave correct
responses at least 5% more often than using the previous day's *E. coli* result. Rossi et al. [7]
analysed 69 samples from two New Jersey rivers and linked higher *E. coli* to higher conductance, lower
pH, source water and rainfall over the previous 72 hours.

**Machine learning.** Stocker et al. [8] predicted *E. coli* concentration in two Maryland irrigation
ponds with four machine learning algorithms and linear regression. Random forest was most often best,
though most differences between algorithms were not significant. Turbidity correlated positively with
*E. coli* in both ponds in every year. They used repeated 10-fold cross-validation and modelled
individual ponds. Nafsin and Li [9] applied machine learning to organic carbon and *E. coli* in rivers
of the Milwaukee basin.

**Validation and metrics.** Roberts et al. [11] recommend blocked cross-validation when data have
temporal, spatial or grouped structure, as monitoring data do. Saito and Rehmsmeier [13] show that
precision-recall plots are more informative than ROC plots for imbalanced classes.

**Labels.** Water quality indices combine several parameters into one score, and many versions exist
[12]. Predicting an index from its own parameters mostly recovers its formula. That is why this study
uses a separately measured result.

**Gap addressed here.** This study combines a statewide dataset, validation on new stations *and* new
years, and a test in a second state.

## 6. Dataset Description

**Source.** The Water Quality Portal [4, 5] combines US federal, state and local monitoring data. I used
stream samples from Virginia DEQ (main data) and Indiana (external test), 2021 to 2025. No explicit data
licence was found on the portal, so the data are cited but not redistributed.

**Choice of dataset.** Eight sources were compared ([Phase 1](phase1_research_design.md)). The popular
Kaggle "Water Potability" data were rejected: I could find no documented rule behind the label, and the
dissolved solids and conductivity columns are not chemically compatible in their usual units.

| | Virginia | Indiana |
|---|---|---|
| Raw result rows | 227,631 | 244,959 |
| Station-days with *E. coli* | 21,538 | 19,404 |
| Stations | 1,438 | 821 |
| Above 410 | 17.2% | 37.2% |
| All four core readings present | 95.9% | 75.9% |
| Turbidity present | 38.8% | 41.5% |

**Splits after cleaning and row selection**

| Split | Core rows | Rows with turbidity | Use |
|---|---|---|---|
| Virginia 2021 to 2024 | 16,537 | 6,748 | Development |
| Virginia 2025 | 4,292 | 1,371 | Test, used once |
| Virginia 2025, new stations | 1,762 | 38 | Stricter test |
| Indiana 2021 to 2025 | 18,804 | 8,049 | External test, used once |

## 7. Methodology

**Cleaning.** Quality-control samples, one rejected result, *E. coli* tests run too late (60) and
misread plates (9) were removed. Units were converted only when recognised. Values that are physically
impossible were set to missing. Unusual but possible values were kept. Several results on one day were
combined by geometric mean. Censored results were labelled only when their limit settled the class.
Brackish coastal stations (334 rows) were left out, because this study concerns fresh water.

**Inputs.** The core set has temperature, pH, dissolved oxygen, conductance and season (day of year as
sine and cosine). The main set adds turbidity. Station, location and anything derived from *E. coli*
were excluded.

**Preprocessing.** Oxygen was also expressed as percent saturation [14]. Conductance and turbidity were
log-transformed. Gaps were filled with the training median and inputs were standardised. All fitted
steps sit inside a scikit-learn [15] pipeline, so they learn from training rows only.

**Validation.** Twelve folds were formed from four years and three groups of stations. Each test fold
contains stations *and* a year that are absent from training. Tuning used inner folds built in the same
way.

**Metrics.** The primary metric is precision-recall AUC (PR-AUC), whose no-skill value equals the
exceedance rate. ROC-AUC, recall, precision, F1, F2, accuracy and Brier score are also reported.
Intervals are 95% bootstrap intervals that resample stations.

**Decision rule, fixed before modelling.** Set each model's threshold to catch at least 80% of
exceedances on held-out development data, then prefer the highest precision, and the simpler model when
results are close. A missed exceedance was judged worse than an extra laboratory test. The 80% figure is
a project choice, not a standard.

**Changes to the original plan**

| Planned | Done | Reason |
|---|---|---|
| Folds grouped by station | Folds with new stations and a new year | Shared dates were found to leak (section 10.2) |
| Missing-value indicators on | Off, tested separately | They reflect how agencies work, not the water |
| All stations | Brackish stations left out | Found during exploration; tested separately |

The first change was made after early scores looked too good. All affected results were discarded and
rerun, and no test data had been used.

## 8. Exploratory Data Analysis

Analysis used 2021 to 2024 only. Row counts, missing values and the exceedance rate for 2025 had been
seen in the data quality check.

- **Turbidity is the strongest signal.** In Virginia, exceedance rises from 3% in the clearest tenth of
  samples to 68% in the most turbid tenth.
- **The core readings are weak alone.** Their rank correlations with *E. coli* lie between -0.17 and 0.09.
- **Outliers carry signal.** Of 152 unusually high turbidity readings, 95% exceeded 410.
- **Years differ.** Virginia's December rate ranged from 3% (2021) to 37% (2023).
- **Indiana is different.** Its median conductance is about five times Virginia's, and its clearest tenth
  of samples still exceeds 410 in 23% of cases.

![Exceedance across tenths of each parameter](figures/05_parameter_relationships.png)
*Figure 1. Share of samples above 410 across tenths of each reading.*

## 9. Experimental Setup

| # | Experiment | Research question |
|---|---|---|
| E1 | Six algorithms, default and tuned, against simple baselines | 1 |
| E2 | Random, station, year and river-basin validation; Indiana | 5 |
| E3 | With and without turbidity on identical rows | 3 |
| E4 | Feature selection by mutual information | 3 |
| E5 | Class weighting against moving the threshold | 4 |
| E6 | Effect of each preprocessing choice | 1 |
| E7 | Errors by *E. coli* level, season and turbidity | 2, 4 |
| E8 | 320 threshold; Indiana by measurement unit | 1 |

The algorithms were logistic regression, decision tree, random forest, support vector machine (SVM),
histogram gradient boosting and k-nearest neighbours (KNN). Tuning used random search with 8 to 15
settings per model, limited by a two-core laptop. Random seeds were fixed, and automated tests check for
leakage. After model and threshold were locked, each test set was scored once.

## 10. Results and Discussion

### 10.1 Which algorithm? (E1)

**Table 1.** Mean PR-AUC over 12 folds. No skill is about 0.17 to 0.18.

| Model | Core, default | Core, tuned | With turbidity, default | With turbidity, tuned |
|---|---|---|---|---|
| Logistic regression | 0.224 | 0.222 | **0.621** | 0.617 |
| Random forest | 0.249 | **0.277** | 0.584 | 0.614 |
| SVM | 0.229 | 0.220 | 0.594 | 0.611 |
| Gradient boosting | 0.263 | 0.271 | 0.596 | 0.610 |
| KNN | 0.228 | 0.276 | 0.476 | 0.607 |
| Decision tree | 0.187 | 0.241 | 0.278 | 0.555 |
| *Season only* | 0.210 | | 0.217 | |
| *Turbidity only* | | | 0.599 | |

With turbidity, all tuned models except the decision tree lie within 0.015 of the best score, while folds
vary by about 0.07. No algorithm is clearly best, which agrees with Stocker et al. [8]. At 80% recall,
logistic regression had the highest precision (35.2%), just ahead of the random forest (35.1%). It was
chosen under the rule in section 7.

### 10.2 How much does weaker validation flatter? (E2)

**Table 2.** PR-AUC of default gradient boosting on the same test rows with the same training size.

| Test rows are | Core | With turbidity |
|---|---|---|
| Random rows | 0.383 | 0.635 |
| At new stations, on dates shared with training | 0.389 | 0.636 |
| At known stations, in a new year | 0.274 | 0.602 |
| **At new stations, in a new year** | **0.263** | **0.596** |

Grouping by station alone did not remove the problem. Conditions on a given day affect many stations, so
a model can recognise the date from other stations. For core readings, random splitting raised the score
from 0.263 to 0.383, an inflation of 46%. This is the main methodological lesson of the study. Holding out
whole river basins as well as the year gave the final model 0.609, close to its 0.621.

### 10.3 Which choices mattered? (E3 to E6, E8)

**Table 3.** Change in PR-AUC from the final model (0.621), on identical rows and folds.

| Change | Effect | 95% interval |
|---|---|---|
| Remove turbidity | **-0.412** | -0.437 to -0.373 |
| Use turbidity only | -0.022 | -0.035 to -0.010 |
| Select the best 4 inputs | -0.009 | -0.018 to -0.001 |
| Class weighting | 0.000 | -0.003 to 0.002 |
| No log transform | -0.017 | -0.026 to -0.010 |
| Delete outliers from training | -0.003 | -0.007 to 0.001 |
| Add brackish stations | +0.004 | 0.000 to 0.007 |

- **Class weighting** did not improve ranking and damaged the probabilities: the average prediction rose
  to 38% when 17% of samples exceeded. Moving the threshold is the better tool.
- **Deleting outliers** was expected to hurt, given section 8. It made almost no difference.
- **More chemistry** helped on the 2,769 rows where it was measured (0.683 to 0.718), but it needs
  laboratory work, which removes the speed advantage. This result is exploratory.
- **The stricter 320 limit** gave a similar score (0.626).

### 10.4 Final tests

**Table 4.** The locked model, with an alert at a probability of 0.1207 or more.

| | Development (held out) | Virginia 2025 | Indiana |
|---|---|---|---|
| Samples | 6,748 | 1,371 | 8,049 |
| Above 410 (no-skill PR-AUC) | 17.0% | 16.8% | 29.4% |
| PR-AUC | 0.621 | 0.564 (0.488 to 0.636) | 0.485 (0.448 to 0.518) |
| ROC-AUC | 0.836 | 0.788 | 0.650 |
| Recall | 80.0% | 74.0% (67.9 to 80.5) | 82.1% (78.7 to 85.0) |
| Precision | 35.2% | 30.9% (26.1 to 35.3) | 32.5% (29.6 to 35.6) |
| F1 / F2 | 0.49 / 0.64 | 0.44 / 0.58 | 0.47 / 0.63 |
| Accuracy | 71.5% | 67.7% | 44.8% |
| Samples raising an alert | 38.7% | 40.4% | 74.1% |

![Precision-recall curves and calibration](figures/09_final_performance.png)
*Figure 2. Precision-recall curves and calibration of the locked model.*

**Virginia 2025.** The model caught 171 of 231 exceedances and missed 60, so it fell short of the 80%
target, although the interval just includes it. It raised 383 false alarms. Average predicted and observed
rates agreed (both 16.8%). Always answering "not above 410" would be 83% accurate and catch nothing, which
shows why accuracy is a poor guide here.

**Indiana.** The model did not transfer. Recall looks high only because three quarters of samples raised
an alert, and 71% of samples below the limit were false alarms. Samples given about a 3% chance exceeded
410 about 20% of the time.

**Compared with turbidity alone.** The gain was 0.021 in 2025 (-0.001 to 0.043) and 0.004 in Indiana
(-0.006 to 0.012). Neither clearly differs from zero. A simple turbidity rule would do almost as well.

### 10.5 Which errors does it make? (E7)

![Alerts by laboratory result](figures/11_alerts_by_ecoli_level.png)
*Figure 3. Share of samples raising an alert, by laboratory result.*

- **Strong contamination is usually caught.** In 2025, 92% of samples above 2,000 raised an alert.
- **Clear water is the blind spot.** At a turbidity of 3 NTU or less, only 2 of 29 exceedances were caught.
- **Turbid water is dependable.** Above 30 NTU, 79% of samples exceeded 410.

### 10.6 Practical value

Testing only the samples that raise an alert would have meant 40% of the laboratory work in 2025, while
missing 26% of exceedances. That could be acceptable for deciding the *order* of testing. It is not
acceptable for deciding whether to test at all.

## 11. Explainability Analysis

Three methods were used: shuffling an input, removing it and refitting, and SHAP values [16, 17]. All
describe the model. **None shows what causes contamination.**

**Table 5.** Importance of each input to the final model type.

| Input | Loss when shuffled | Loss when removed and refitted | Mean SHAP size, 2025 |
|---|---|---|---|
| Turbidity | 0.434 | **0.412** | 1.20 |
| Season | 0.149 | 0.021 | 1.02 |
| Temperature | 0.078 | 0.007 | 1.22 |
| Dissolved oxygen | 0.049 | 0.004 | 0.55 |
| Conductance | 0.004 | -0.005 | 0.21 |
| pH | 0.001 | -0.002 | 0.04 |
| *Temperature, season and oxygen together* | 0.060 | 0.024 | 0.53 |

**The methods disagree, and the reason matters.** SHAP alone would rank temperature first. But temperature
and season contributions have a correlation of -0.88 and mostly cancel, and removing temperature costs
almost nothing. With correlated inputs, SHAP sizes should not be read as importance without a refitting
check.

![SHAP summary](figures/13_shap_summary.png)
*Figure 4. SHAP values for Virginia 2025. The bottom row combines temperature, season and oxygen.*

**Stability.** Every coefficient except pH kept its sign in all 12 folds. Turbidity ranked first when
shuffled in every year and season, in both states and in the random forest. In Indiana, however, shuffling
it cost only 0.19, against 0.40 in Virginia 2025: the model relied on turbidity just as heavily, but it
was a weaker guide there.

**A missed case.** The highest *E. coli* result that the model missed in 2025 was 6,294, about 15 times the
limit. The water had a turbidity of 6.5 NTU, and the prediction was 6%.

## 12. Limitations

- **No rainfall or streamflow.** Earlier studies found rainfall useful [6, 7]. It may explain part of the
  missing skill and the differences between years.
- **One test year** cannot show how much results vary between years. The bootstrap intervals do not cover
  this either.
- **New stations are barely tested with turbidity in 2025** (38 samples, 3 exceedances). Evidence for new
  places comes mainly from cross-validation.
- **Samples with turbidity are not a random subset,** and stations are chosen by agencies for their own
  purposes. The rates here do not describe all streams.
- **Labels near 410 are uncertain,** because *E. coli* counts vary between repeat samples.
- **cfu and MPN results were treated as equivalent.** Virginia reports only cfu, so this could be examined
  only in Indiana.
- **Small tuning budget** and several comparisons, so narrow differences deserve caution.
- **The literature review is not systematic,** and three studies were not read in full.

## 13. Conclusion

1. **Algorithm:** with turbidity, no algorithm was clearly best, so the simplest was chosen.
2. **Readings:** turbidity dominates, and this is stable within Virginia.
3. **Extra inputs:** turbidity is essential, the other field readings add little, and feature selection
   does not help.
4. **Balance of errors:** the threshold controls it. Class weighting does not help.
5. **Validation:** shared dates inflated scores substantially, even with stations separated.

Field readings can help order laboratory testing of Virginia stream samples, but most of that value comes
from turbidity alone. The model missed about one exceedance in four, is nearly blind in clear water, and
failed in a second state. It does not replace laboratory testing and must not be used to judge whether
water is safe.

**Future work.** Add rainfall and streamflow, test recalibration with a small amount of local data, and
collect turbidity at new stations.

**Reproducibility.** Code, tests, saved results and notebooks are in this repository. The
[README](../README.md) lists the steps. The portal is live, so a new download may differ slightly.

## References

1. US EPA (2012). *2012 Recreational Water Quality Criteria* (fact sheet). EPA-820-F-12-061. https://www.epa.gov/sites/default/files/2015-10/documents/rec-factsheet-2012.pdf
2. Virginia Administrative Code, 9VAC25-260-170. *Bacteria; other recreational waters*. https://law.lis.virginia.gov/admincode/title9/agency25/chapter260/section170/ (accessed 26 December 2026)
3. US EPA (2009). *Method 1603: Escherichia coli (E. coli) in Water by Membrane Filtration Using Modified mTEC*. https://19january2017snapshot.epa.gov/sites/production/files/2015-08/documents/method_1603_2009.pdf
4. National Water Quality Monitoring Council, USGS, & US EPA. *Water Quality Portal*. https://doi.org/10.5066/P9QRKUVJ (accessed December 2026)
5. Read, E. K., Carr, L., De Cicco, L., Dugan, H. A., Hanson, P. C., Hart, J. A., Kreft, J., Read, J. S., & Winslow, L. A. (2017). Water quality data for national-scale aquatic research: The Water Quality Portal. *Water Resources Research*, 53(2), 1735-1745. https://doi.org/10.1002/2016WR019993
6. Francy, D. S., Brady, A. M. G., Carvin, R. B., Corsi, S. R., Fuller, L. M., Harrison, J. H., Hayhurst, B. A., Lant, J., Nevers, M. B., Terrio, P. J., & Zimmerman, T. M. (2013). *Developing and implementing the use of predictive models for estimating water quality at Great Lakes beaches*. USGS Scientific Investigations Report 2013-5166. https://doi.org/10.3133/sir20135166
7. Rossi, A., Wolde, B. T., Lee, L. H., & Wu, M. (2020). Prediction of recreational water safety using *Escherichia coli* as an indicator: Case study of the Passaic and Pompton rivers, New Jersey. *Science of the Total Environment*, 714, 136814. https://doi.org/10.1016/j.scitotenv.2020.136814
8. Stocker, M. D., Pachepsky, Y. A., & Hill, R. L. (2022). Prediction of *E. coli* concentrations in agricultural pond waters: Application and comparison of machine learning algorithms. *Frontiers in Artificial Intelligence*, 4, 768650. https://doi.org/10.3389/frai.2021.768650
9. Nafsin, N., & Li, J. (2023). Prediction of total organic carbon and *E. coli* in rivers within the Milwaukee River basin using machine learning methods. *Environmental Science: Advances*, 2(2), 278-293. https://doi.org/10.1039/d2va00285j
10. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
11. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913-929. https://doi.org/10.1111/ecog.02881
12. Uddin, M. G., Nash, S., & Olbert, A. I. (2021). A review of water quality index models and their use for assessing surface water quality. *Ecological Indicators*, 122, 107218. https://doi.org/10.1016/j.ecolind.2020.107218
13. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
14. Benson, B. B., & Krause, D. (1984). The concentration and isotopic fractionation of oxygen dissolved in freshwater and seawater in equilibrium with the atmosphere. *Limnology and Oceanography*, 29(3), 620-632. https://doi.org/10.4319/lo.1984.29.3.0620
15. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12(85), 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
16. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*. https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
17. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
