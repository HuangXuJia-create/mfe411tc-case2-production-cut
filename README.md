# MFE411TC Case 2: Production Cut Analysis

Coursework code for MFE411TC (Big Data Analysis for Manufacturing, Route A - Case 2).
This project uses machine telemetry and grinding-disk usage data (`Cut.csv`) to predict panel defect outcomes (`Y`) and identify the main process parameters linked to defects.

## Data

Following the module confidentiality rules, `data/Cut.csv` is ignored in `.gitignore` and not uploaded here.
To run the full pipeline locally, place `Cut.csv` under `data/Cut.csv`.

## Requirements & How to Run

Tested with Python 3.12 (`numpy`, `pandas`). Generating PNG charts via `src/charts.py` also requires LibreOffice (`soffice`) and `pdftoppm`.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 run_pipeline.py
```

Outputs (metrics JSON and figures) are written to `outputs/`.

## Files

- `run_pipeline.py`: Main script that runs data audit, 10-fold CV, holdout evaluation, permutation importance, noise tests, and plotting.
- `src/data_audit.py`: Checks duplicates (2,798 -> 2,556), missing values, constant/duplicate columns, and univariate correlations (`r_Y`, Cohen's `d`).
- `src/preprocessing.py`: Drops constant/exact-duplicate columns (23 -> 19 features), builds optional domain features (+5), and fits Z-score scaling inside each training fold.
- `src/models.py`: NumPy implementations of L2 logistic regression, CART decision tree, random forest, and histogram-based GBDT.
- `src/evaluation.py`: Stratified splitting, ROC-AUC/PR-AUC/F1 metrics, single-feature and subsystem-grouped permutation importance, and disk-usage band analysis.
- `src/charts.py`: Generates the 4 summary figures used in the coursework report.
- `tests/test_pipeline.py`: Unit tests for audit checks, leakage-free scaling, split coverage, and model sanity checks.
