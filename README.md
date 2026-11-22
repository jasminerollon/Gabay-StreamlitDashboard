# PROJTITLE - A Web App
# Predicting Functional Literacy in the Philippines: Education, Economic, and Digital Access Factors

CSE 15 final project. We use the 2024 PSA Functional Literacy, Education and Mass Media Survey (FLEMMS)
to estimate literacy levels across regions, compare predictive models, and study how economic status
and digital access relate to literacy. A Streamlit dashboard presents the results for program planners.

## Research questions
1. What proportion of Filipinos aged 10-64 falls into each of the four literacy levels in each region?
2. Which model (logistic regression, random forest, XGBoost or MLP) most accurately predicts literacy level on unseen households?
3. How strongly is digital access (household access and individual digital skills) associated with literacy level after accounting for household economic status?

Literacy levels: 0 illiterate, 1 low-literate, 2 basic but not functional, 3 functional.
"Not functionally literate" means levels 0-2.

## Team Babylon
CALUB, Jon Delvic B.\
ERESE, Zeus Marc C.\
MAGNO, Miguel Ryan N.\
PADUA, Niña Aida B.\
PARAYNO, Hannah P.\
PUEBLO, Danielle Joy E.\
ROLLON, Jasmine S.

## Requirements
Python 3.11 or newer and about 4 GB of free RAM.

## Run order (from the repo root)

**1. Set up**
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Add the raw data** to `data/raw/` (names must match exactly):
- `FLEMMS_PUF_2024_Volume1_-_RTF2.CSV`
- `FLEMMS_PUF_2024_Volume1_-_MEMBER.CSV`
- `FLEMMS_PUF_2024_Volume1_-_RTF1.CSV`
- `FLEMMS_PUF_2024_Volume2_-_RTF3.CSV`

**3. Build the data and indices** (2-3 minutes)
```
python -m scripts.run_pipeline
```
Expect: 468,643 rows with weighted shares `[3.8, 3.1, 22.3, 70.8]`, then 163,655 households for each index.
Creates `data/processed/analysis.parquet`, `wealth.parquet`, `digital.parquet`, and the `data_*` tables and graphs in `reports/`.

**4. Run the notebooks for RQ1 and RQ3** (Run All): `01_data_audit`, `02_weighted_profile_rq1`,
`03_wealth_index`, `06_digital_association_rq3` (about 10 minutes).

**5. Train the RQ2 models** (about 12 minutes on one CPU; faster with more cores)
```
python -m src.models.train
```
Check the code first with `python -m src.models.train --quick` (about 30 seconds; it writes `quick_` files, delete them afterwards).
Creates `models/rq2_probs.npz`, `models/best_model.joblib` and `reports/tables/rq2_best_params.csv`.
Steps 3 and 5 together: `python -m scripts.run_pipeline --train`.

**6. Run the notebooks for RQ2** (Run All): `04_model_comparison_rq2` (about 2 minutes), then
`05_economic_ablation_rq2` (about 15 minutes).

## Using the data and models in code
```python
from src.features.build_features import load, get_xy, encode, with_indices
df = load()                                   # with_indices(df) adds the wealth and digital indices
X_tr, y_tr, w_tr = get_xy(df, "C", "train")   # feature set "A", "B" or "C"
# subsets: train, val, test, prov_train, prov_val, prov_test
```
Models are defined in `src/models/` and trained with `fit` and `proba` from `src/models/train.py`.
Tuned settings are in `reports/tables/rq2_best_params.csv` (`load_params()` reads them).

## Project rules
- Population estimates (RQ1, RQ3) use the `weight` column. Models train unweighted with balanced class weights.
- Tune on `val`. The winner is chosen on validation macro-F1. Open `test` only for final results.
- Never use the literacy-defining columns as predictors (`tests/test_no_label_leakage.py` checks this).
- Splits are by household, so no household appears in two sets.
- Work on your own branch and merge through a reviewed merge request.

## Troubleshooting
- `No module named 'src'`: run from the repo root with `python -m ...`.
- `FileNotFoundError` in `data/raw`: check the file names above.
- `pyarrow` error: `pip install pyarrow`.
- `cannot unpack non-iterable NoneType` in `train.py`: `get_xy` in `build_features.py` is missing its final `return` line.
- XGBoost "Category index ... floating point dtype": `get_xy` is missing the `.astype(int)` in the categorical loop.
- `KeyError` or a missing parquet in notebooks 03, 05 or 06: step 3 has not been run.
- Notebook cannot find `data/...`: the first (repo-root) cell is missing.
- Out of memory: close other programs. Step 3 peaks at about 2 GB.