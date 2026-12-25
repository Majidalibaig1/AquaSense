# AquaSense Phase 1: Dataset Investigation and Research Design

Date: 25 December 2026. Written before any model was trained and kept as the original plan. The
[research report](research_report.md) lists what changed.

## 1. Recommendation

Use stream monitoring data from the Virginia Department of Environmental Quality (DEQ), obtained through the US Water Quality Portal (WQP), to answer this question:

> Can routine physical and chemical readings (temperature, pH, dissolved oxygen, specific conductance and, where available, turbidity and others) classify whether a stream sample's *E. coli* result exceeds 410 per 100 mL?

Reasons:

- **The label is measured, not invented.** It comes from a separate laboratory result and a published threshold.
- **The label is not computed from the inputs.** This avoids the circularity found in many "water quality index" classification projects.
- **The problem is useful.** Culture-based *E. coli* tests take about a day; field readings are immediate.
- **The data support strong validation**, by station, by year and in a second state.

Accuracy will probably be modest. That is expected for this problem, and an honest modest result is worth more than an inflated one.

## 2. Problem definition

**Target.** `exceeds_410 = 1` if *E. coli* > 410 per 100 mL, otherwise 0.

**Source of the threshold.** EPA's 2012 Recreational Water Quality Criteria give a statistical threshold value (STV) of 410 cfu/100 mL with a geometric mean of 126 (Recommendation 1) [1]. Virginia has adopted the same two values in regulation 9VAC25-260-170, over an assessment period of up to 90 days [2].

**What the label does not mean.**

- The STV is a value that no more than 10% of samples in an assessment period should exceed. One sample above 410 is **not** a regulatory violation. Our label is a sample-level screening label based on that number.
- It concerns recreational contact, **not drinking water**. "Not exceeding" does not mean safe to drink or swim in.
- *E. coli* is an indicator of fecal contamination. It does not measure chemical hazards or every pathogen.

### Research questions

1. Which algorithm best identifies exceedances on stations and years it has not seen?
2. Which parameters contribute most to predictions, and is the ranking stable across seasons and data subsets?
3. Do extra parameters (turbidity, solids, nutrients, ions) or feature selection improve on four basic field readings?
4. How do class weighting and threshold choice change the balance between missed exceedances and false alarms?
5. How much does ordinary random splitting overstate performance compared with station-grouped and temporal validation?

## 3. Datasets examined

| Dataset | Size and scope | Label | Licence | Decision |
|---|---|---|---|---|
| **WQP** (USGS/EPA) [3] | US-wide, multi-agency | None; can be derived from measured *E. coli* | No explicit data licence found; citation given, liability disclaimer applies | **Selected** |
| Kaggle "Water Potability" | 3,276 rows, 9 features | `Potability`, origin undocumented in what I could access | Not verified (page did not load) | Rejected |
| UCI 733 Water Quality Prediction [4] | 705 instances, Georgia, USA | Next-day pH (regression) | CC BY 4.0 | Rejected: wrong task |
| UCI 106 Water Treatment Plant [5] | 527 instances | Wastewater plant operating state | CC BY 4.0 | Rejected: plant operation, small |
| UCI 118 CoIL 1999 [6] | 340 samples, European rivers | Algae frequencies (regression) | Not verified | Rejected: small, wrong task |
| GRQA [7] | Over 17 million observations, 42 parameter forms | None | CC BY 4.0 | Rejected: nutrient, carbon, oxygen and sediment focus; 1.1 GB |
| UNEP GEMStat archive [8] | Over 50 million measurements, 42 countries, 1906 to 2024 | None | CC BY 4.0 | Backup option; coverage of paired readings not checked |
| England Water Quality Archive [9] | About 58 million measurements since 2000 | None | Open Government Licence v3.0 | Backup option; coverage of paired readings not checked |

WHO publishes guidelines rather than a sample-level labelled dataset, so it is a reference source here, not a data source.

### Why not the popular Kaggle dataset

I checked summary statistics from a public mirror (3,276 rows, which matches the commonly cited size):

- **Dissolved solids average about 22,000 mg/L while conductivity averages about 426 uS/cm.** These are chemically incompatible: water that salty would conduct tens of thousands of uS/cm. The column names carry no units, so a unit error is possible, but it is undocumented.
- **pH spans exactly 0 to 14**, which is implausible for ordinary water supplies.
- About 39% of rows are labelled potable with no labelling rule that I could find.

This does not prove the data are synthetic. It does mean the label cannot support scientific claims. The report can use this as a short case study in data provenance.

### Why not a water quality index (WQI) label

A WQI is a formula applied to parameters such as pH, dissolved solids and nitrate. Training a model on those same parameters mostly teaches it the formula, which gives very high accuracy and no new knowledge. This is a form of leakage; see Kapoor and Narayanan [10] for how leakage undermines published results.

## 4. What the real data look like

I pulled one-month samples of stream results. Percentages are the share of station-days with an *E. coli* result that also have the parameter.

| Sample | Station-days | Stations | Exceed 410 | Temp | pH | DO | Conductance | Turbidity |
|---|---|---|---|---|---|---|---|---|
| Virginia, Jul 2018 | 511 | 484 | 26% | 99% | 98% | **3%** | 99% | 28% |
| Virginia, Oct 2021 | 323 | 323 | 21% | 100% | 100% | 100% | 99% | 47% |
| Virginia, Apr 2022 | 388 | 340 | 17% | 100% | 100% | 100% | 100% | 36% |
| Virginia, Jul 2023 | 509 | 325 | 18% | 99% | 99% | 98% | 98% | 26% |
| Indiana, Jul 2018 | 125 | 90 | 50% | 94% | 94% | 77% | 86% | 90% |
| Indiana, Oct 2021 | 387 | 194 | 54% | 91% | 89% | 93% | 60% | 39% |
| Indiana, Jul 2023 | 416 | 200 | 48% | 95% | 93% | 93% | 75% | 49% |

Exceedance rates are calculated over numeric results only. These are samples, not final dataset statistics.

**Volume.** Virginia DEQ streams have 24,339 *E. coli* results for 2022 to 2026, or about 4,500 to 5,300 a year. All four basic readings were present for 97% to 100% of station-days in the three samples from 2021 onward.

**Problems found, and what they imply**

1. **Dissolved oxygen is nearly absent in Virginia's 2018 sample.** A partial year-by-year count suggests a gap from about 2017 to 2019. The study should start in 2021.
2. **Turbidity is missing for more than half of Virginia station-days**, and nitrate, chloride, sulfate and hardness are sparser still. Imputing them everywhere would mostly manufacture data.
3. **Units vary** (`cfu/100mL` and `MPN/100mL`), and some agencies report *E. coli* rows in `hours`, which are not concentrations. In the Texas sample most units were `None`.
4. **Some results are censored** ("Present Above Quantification Limit" and similar).
5. **Some station-days have several *E. coli* results**, which may be replicates or quality-control samples. The `narrowResult` download has no activity-type column to tell them apart, so Phase 2 should use the fuller `resultPhysChem` profile.
6. **Large requests are slow.** One-month requests took about 20 to 60 seconds, so the script must download in chunks, resume and verify completeness.
7. **Legacy WQP services exclude USGS data added after 11 March 2024** [3]. This does not affect state agency data submitted through EPA.

## 5. Proposed dataset

| Item | Choice |
|---|---|
| Main data | Virginia DEQ (`21VASWCB`), streams, 1 Jan 2021 to 31 Dec 2025 |
| Expected size | Roughly 20,000 station-days (estimate; confirm after download) |
| External test | Indiana (`INSTOR_WQX`), same period |
| Unit of analysis | One station on one date |
| Core features | Water temperature, pH, dissolved oxygen, specific conductance, season (cyclic day of year) |
| Extended features | Core plus turbidity; suspended solids, nitrate, chloride, sulfate and hardness if coverage allows |

**Excluded from the features:** *E. coli* itself, any other fecal indicator, station ID, agency and coordinates. Location would let a model memorise which places are polluted. Coordinates are kept for maps and grouping.

**Two feature sets, compared fairly.** The core set uses nearly all samples. The extended set uses only samples where turbidity was measured. To judge whether extra features help, both sets are scored on the **same rows**. Those rows are not a random subset, which the report must state.

**Label rules for awkward results**

- Below a detection limit that is at or under 410: class 0.
- Above an upper limit that is at or over 410: class 1.
- Any other censored or unclear result: drop and count.
- Unrecognised units: drop and count.
- cfu and MPN are treated as equivalent, with a check on each separately.
- Quality-control samples are removed; genuine replicates are combined by geometric mean.

## 6. Methodology

### Validation

Samples from one station resemble each other, so random splitting can overstate performance. Blocked validation is recommended for data with this kind of structure [11].

1. **Development data:** 2021 to 2024. All tuning, selection and threshold setting happens here with `StratifiedGroupKFold`, grouped by station.
2. **Final temporal test:** 2025, used once. Results are also reported for 2025 samples from stations not seen in development.
3. **External test:** Indiana, with no retraining. Its exceedance rate is about double Virginia's in most samples, so calibration may fail there. That is a finding, not a reason to hide the result.
4. **Leakage demonstration:** random cross-validation is run only to measure how optimistic it is (question 5).

### Preprocessing

- Impute (median, with missing indicators), scale and select features inside a scikit-learn `Pipeline`, fitted on training folds only.
- Log-transform skewed variables such as conductance and turbidity.
- Remove only values that are physically impossible or clearly in the wrong unit. High turbidity or conductance often reflects storms or pollution, which is the signal of interest. Report results with and without any justified removal.

### Models

- **Baselines:** always predicting the majority class, a season-only model, and logistic regression on turbidity alone (extended subset).
- **Candidates:** Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting and KNN, each at default and tuned settings.

### Metrics and model choice

- **Primary metric: precision-recall AUC**, which is more informative than ROC-AUC on imbalanced data [12]. Its no-skill value equals the exceedance rate, so it is always shown beside that rate.
- **Also reported:** ROC-AUC, precision, recall, F1, F2, accuracy, confusion matrix and Brier score.
- **Cost of errors:** a missed exceedance may expose people to contaminated water; a false alarm costs an extra lab test. Proposed rule, fixed in advance: choose the threshold giving at least 80% recall on out-of-fold development predictions, then prefer the model with the highest precision. The 80% figure is a project choice, not a standard.
- **Uncertainty:** bootstrap confidence intervals, resampling stations rather than rows. If two models are indistinguishable, prefer the simpler one.

### Experiments

| # | Experiment | Question |
|---|---|---|
| E1 | Baselines against six models, default and tuned | 1 |
| E2 | Random, grouped, temporal and external validation | 5 |
| E3 | Core against extended features on identical rows | 3 |
| E4 | With and without feature selection | 3 |
| E5 | No weighting, class weighting, threshold tuning | 4 |
| E6 | Before and after justified cleaning | 1 |
| E7 | False positives and negatives by season, and near the 410 cutoff | 2, 4 |
| E8 | Sensitivity: 320 threshold (EPA Recommendation 2), cfu only, MPN only | 1 |

### Explainability

Permutation importance on held-out data, SHAP values [13], and a stability check across folds and seasons. Correlated features can share or swap importance, so rankings need caution. These methods describe the model, not the causes of contamination.

## 7. Related work

I confirmed the bibliographic details below, but have read only abstracts or summaries of [14] to [16]. **Read the full papers before citing their findings in the final report.**

- Francy et al. (2013) [14] built models for Great Lakes beaches and compared them with using the previous day's *E. coli* result. Their candidate variables included turbidity and water temperature.
- Rossi et al. (2020) [15] predicted recreational water safety in two New Jersey rivers using *E. coli* as the indicator. Specific conductance and recent rainfall were reported as associated with higher *E. coli*.
- Stocker et al. (2022) [16] compared machine learning algorithms for *E. coli* in agricultural ponds.
- Nafsin and Li (2023) [17] applied machine learning to *E. coli* and organic carbon in the Milwaukee River basin. Reported *E. coli* performance was much weaker than for organic carbon.
- Uddin et al. (2021) [18] review water quality index models, which is background for section 3.

**Possible contribution.** A statewide, reproducible comparison that measures the gap between random and station-grouped validation and tests transfer to another state. I have not done a systematic search, so do not claim novelty yet.

## 8. Limitations known in advance

- Rainfall and streamflow are strong drivers of *E. coli* and are not included. Adding rainfall is an optional extension.
- Stations are mostly chosen for monitoring purposes, not at random, so exceedance rates do not describe all Virginia streams.
- *E. coli* counts vary between repeat samples, so labels near 410 are noisy and limit achievable performance.
- Results apply to streams in the studied states, not to tap water, groundwater or other countries.

**Disclaimer for the dashboard:** "AquaSense estimates whether a stream sample resembles past samples with *E. coli* above 410 per 100 mL. It is an educational tool. It is not a laboratory test, regulatory assessment or confirmation that water is safe for drinking or recreation."

## 9. Next steps

**Phase 2, after approval:** set up the repository, write the chunked download script, build the station-day table and produce a data-quality report. Continue only if:

- at least 10,000 usable station-days remain;
- the four core readings are each at least 90% complete;
- the exceedance rate is between 5% and 50%.

If these fail, switch the main dataset to Indiana, or reconsider the backup archives.

## References

1. US EPA (2012). *2012 Recreational Water Quality Criteria* (fact sheet), EPA-820-F-12-061. https://www.epa.gov/sites/default/files/2015-10/documents/rec-factsheet-2012.pdf
2. Virginia Administrative Code, 9VAC25-260-170. https://law.lis.virginia.gov/admincode/title9/agency25/chapter260/section170/ (recheck the current text before submission)
3. Water Quality Portal. Washington (DC): National Water Quality Monitoring Council, USGS, EPA. https://doi.org/10.5066/P9QRKUVJ. See also Read, E. K., et al. (2017). Water quality data for national-scale aquatic research: The Water Quality Portal. *Water Resources Research*, 53(2), 1735-1745. https://doi.org/10.1002/2016WR019993
4. UCI Machine Learning Repository, Water Quality Prediction (ID 733). https://archive.ics.uci.edu/dataset/733/water+quality+prediction
5. UCI Machine Learning Repository, Water Treatment Plant (ID 106). https://doi.org/10.24432/C5FS4C
6. UCI Machine Learning Repository, CoIL 1999 Competition Data (ID 118). https://doi.org/10.24432/C59W45
7. Virro, H., Amatulli, G., Kmoch, A., Shen, L., & Uuemaa, E. (2021). GRQA: Global River Water Quality Archive. *Earth System Science Data*, 13(12), 5483-5507. https://doi.org/10.5194/essd-13-5483-2021
8. UNEP GEMS/Water (2026). *Global Freshwater Quality Archive*. Zenodo. https://doi.org/10.5281/zenodo.18459694
9. Environment Agency, Water Quality Archive. https://environment.data.gov.uk/water-quality/
10. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
11. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913-929. https://doi.org/10.1111/ecog.02881
12. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
13. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
14. Francy, D. S., et al. (2013). *Developing and implementing the use of predictive models for estimating water quality at Great Lakes beaches*. USGS Scientific Investigations Report 2013-5166. https://doi.org/10.3133/sir20135166
15. Rossi, et al. (2020). Prediction of recreational water safety using *Escherichia coli* as an indicator: case study of the Passaic and Pompton rivers, New Jersey. *Science of the Total Environment*, 714, 136814. https://doi.org/10.1016/j.scitotenv.2020.136814
16. Stocker, Pachepsky, & Hill (2022). Prediction of *E. coli* concentrations in agricultural pond waters: Application and comparison of machine learning algorithms. *Frontiers in Artificial Intelligence*, 4, 768650. https://doi.org/10.3389/frai.2021.768650
17. Nafsin, & Li (2023). Prediction of total organic carbon and *E. coli* in rivers within the Milwaukee River basin using machine learning methods. *Environmental Science: Advances*, 2(2), 278-293. https://doi.org/10.1039/d2va00285j
18. Uddin, Nash, & Olbert (2021). A review of water quality index models and their use for assessing surface water quality. *Ecological Indicators*, 122, 107218. https://doi.org/10.1016/j.ecolind.2020.107218
