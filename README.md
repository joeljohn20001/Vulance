# Property Valuation Engine

This project uses the Kaggle House Prices - Advanced Regression Techniques data to develop an auditable, leak-free property valuation workflow.

## Project modules

1. **Module 1 — Data audit and leak-free preprocessing** — `modules/module_01_data_audit/notebooks/01_data_audit.ipynb` audits feature types, missing values, and unusual sales. Its pipeline is in `modules/module_01_data_audit/src/preprocessing.py`; tests and reports are kept with the module.
2. **Module 2** — reserved as an empty scaffold until its official requirements are provided.

`app/app.py` remains a placeholder for a future Streamlit prediction app. No regression model or prediction code has been implemented.

## Data and reports

The Kaggle data is not committed to Git. Place `train.csv`, `test.csv`, and `data_description.txt` in `data/raw/` before running the notebook. An untouched copy of the original download, including `sample_submission.csv`, is retained under `data/raw/original_download/`. Module 1 reports are in `modules/module_01_data_audit/reports/`.

The outlier review flags large living-area/low-price sales for investigation but retains the observations by default: the supplied files do not establish that they are erroneous. No model results or predictions are fabricated.

## Run and test

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

From the project directory, run the Module 1 leakage test:

```powershell
python -m pytest -q modules\module_01_data_audit\tests\test_no_leakage.py
```

The test runs cross-validation and verifies that the preprocessor receives only the training-row indices in each fold.
