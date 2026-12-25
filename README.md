# AquaSense

**Explainable machine learning for screening stream samples for *E. coli*.**

Laboratory *E. coli* tests take about a day. Field meters give turbidity, temperature, pH, dissolved
oxygen and conductance in minutes. This project tests whether those readings can tell which stream
samples probably exceed 410 *E. coli* per 100 mL, using about 41,000 station-days of public monitoring
data.

> **Not a safety tool.** The label applies a recreational water value to single samples. A prediction is
> not a laboratory test or a regulatory assessment, and it never shows that water is safe to drink or
> swim in.

![AquaSense prediction page](reports/figures/dashboard_prediction.png)

## Results

The final model, logistic regression with turbidity, was locked before testing and tested once.

| | Virginia 2025 | Indiana (another state) |
|---|---|---|
| Exceedances caught (recall) | 74% | 82% |
| Alerts that were right (precision) | 31% | 33% |
| Samples raising an alert | 40% | 74% |
| Precision-recall AUC (no skill) | 0.56 (0.17) | 0.49 (0.29) |

- **Turbidity does most of the work.** Five of six algorithms performed alike once it was included.
- **It missed its 80% recall target in 2025,** and it is nearly blind in clear water.
- **It does not transfer to Indiana,** where it raises far too many alerts.
- **Validation matters.** Sharing sampling dates between training and test data inflated scores without
  turbidity by almost half.
- **SHAP alone would have misled.** It ranks temperature first, but removing temperature costs almost
  nothing.

Read the full [research report](reports/research_report.md).

## Quick start

Requires Python 3.12. In Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dashboard opens at http://localhost:8501 and needs no data download. For one prediction in the
terminal:

```powershell
python -m src.predict --date 2025-07-15 --turbidity 12 --temperature 22 --ph 7.4 --oxygen 7.5 --conductance 180
```

Run the tests with `python -m pytest`. Tests that need the full data are skipped if it is absent.

## Repository

| Path | Contents |
|---|---|
| `app/` | Streamlit dashboard with five pages |
| `src/` | Download, cleaning, features, training, evaluation, explanation, prediction |
| `notebooks/` | Six executed notebooks, from data collection to explainability |
| `tests/` | Automated tests, including leakage checks |
| `reports/` | Research report, phase reports, figures and result tables |
| `models/` | The small final model used by the dashboard |
| `data/` | How to rebuild the data (not stored here) |

## Reproduce the study

Run in this order. The download takes one to two hours and training tens of minutes on two cores.

```powershell
python -m src.download_data
python -m src.data_preprocessing
python -m src.quality_report
python -m src.eda
python -m src.leakage_check
python -m src.train
python -m src.evaluate
python -m src.experiments
python -m src.final_model lock
python -m src.final_model test
python -m src.error_analysis
python -m src.explain
python -m src.dashboard_data
```

The final test refuses to run twice, so that the model cannot be adjusted after seeing the answer. To
repeat the whole study from the start, first delete `reports/results/final_test_results.csv`. The data
source is live, so new downloads may differ slightly.

## Reports by phase

1. [Research design](reports/phase1_research_design.md)
2. [Data quality](reports/phase2_data_quality.md)
3. [Exploratory analysis](reports/phase3_exploratory_analysis.md)
4. [Preprocessing](reports/phase4_preprocessing.md)
5. [Model training](reports/phase5_model_training.md)
6. [Evaluation](reports/phase6_evaluation.md)
7. [Explainability](reports/phase7_explainability.md)
8. [Dashboard](reports/phase8_dashboard.md)

## Data source

Water Quality Portal (National Water Quality Monitoring Council, USGS, EPA),
https://doi.org/10.5066/P9QRKUVJ. Data collected by Virginia DEQ and Indiana agencies. The portal states
no explicit data licence that I could find, so raw data are not redistributed here. See
[data/README.md](data/README.md).

## Author and license

Majid Ali Baig, BS Computer Science, University of Management and Technology, Lahore.

The code is available under the [MIT License](LICENSE). The license does not cover the Water Quality
Portal data.
