# AquaSense Phase 8: Dashboard

Run it from the repository root with `streamlit run app/streamlit_app.py`.

| Page | What it shows |
|---|---|
| Overview | The question, 2025 test results, what the model can and cannot do |
| Exploratory analysis | Exceedance by reading, month and station, with state and year filters |
| Model performance | Model comparison, final tests, confusion matrix, classification report, alert level explorer |
| Prediction | A form, the predicted chance, what moved it, and warnings |
| Explainability | Input importance, SHAP values, the turbidity effect and stability |

## Design decisions

- **The model is not changed.** The app loads the model and threshold locked in Phase 6.
- **It works from a fresh clone.** It reads small summary files (`reports/results/dashboard_*.csv`)
  instead of the full data. `python -m src.dashboard_data` rebuilds them.
- **Explanations are exact.** For logistic regression, SHAP values are each weight times the
  difference from the training average. A test confirms that they match the SHAP library.
- **Temperature, season and oxygen are one bar,** because separate bars would mislead
  ([Phase 7](phase7_explainability.md)).
- **The alert level explorer uses development data only,** so it cannot be used to tune the model on
  the test results.

## Safety behavior

- The prediction page opens with a warning, and every page ends with one.
- "No alert" always says that it does not mean the water is safe.
- Turbidity is required. Other empty readings are filled with a typical training value, and the
  page says so.
- Impossible readings are refused. Unusual ones, and clear water (3 NTU or less), give a warning.
- Choosing a stream outside Virginia warns that the model failed in Indiana.

Testing found one serious error, now fixed and covered by a test: clearing the turbidity field set
it to 0, which looked like very clear water and gave "No alert".

## Limits

- The app has not been published. It accepts connections only from the computer it runs on
  (`address` in `.streamlit/config.toml`).
- Entered readings are used only for the calculation and are not saved.
- `models/final.joblib` must be loaded with the scikit-learn version in `requirements.txt`. Only
  load joblib files from sources you trust.
