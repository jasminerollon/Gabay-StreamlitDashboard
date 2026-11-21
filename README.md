# PROJTITLE - A Web App
## Predicting Functional Literacy in the Philippines: Education, Economic, and Digital Access Factors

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
CALUB, Jon Delvic B.
ERESE, Zeus Marc C.
MAGNO, Miguel Ryan N.
PADUA, Niña Aida B.
PARAYNO, Hannah P.
PUEBLO, Danielle Joy E.
ROLLON, Jasmine S.

## Requirements
Python 3.10+ and about 4 GB of free RAM.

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

**3. Build the analysis dataset** (about 1 minute)
```
python -m src.data.splits
```
Expect: 468,643 rows and weighted shares `[3.8, 3.1, 22.3, 70.8]`. Creates `data/processed/analysis.parquet`.

**4. Build the indices**
```
python -m src.features.wealth_index
python -m src.features.digital_index
```
Expect: 163,655 households each. Creates `wealth.parquet` and `digital.parquet`.

**5. Run the tests**
```
python -m pytest -q
```
Expect: `10 passed`.

**6. Run the notebooks in order** (`notebooks/01_` to `06_`). Each starts with a cell that moves to the repo root.

Steps 3-5 in one go: `bash scripts/run_pipeline.sh`.

## Using the data in code
```python
from src.features.build_features import load, get_xy, encode, with_indices
df = load()                                   # add with_indices(df) for wealth / digital index
X_tr, y_tr, w_tr = get_xy(df, "B", "train")   # feature set "A", "B" or "C"; subsets: train, val, test, prov_train, prov_test
```

## Project rules
- Population estimates (RQ1, RQ3) use the `weight` column. Models train unweighted with class balancing.
- Tune on `val`. Open `test` once, at the end.
- Never use the literacy-defining columns as predictors (`tests/test_no_label_leakage.py` checks this).
- Splits are by household, so no household appears in two sets.
- Work on your own branch and merge through a reviewed merge request.

## Troubleshooting
- `No module named 'src'`: run from the repo root with `python -m ...`.
- `FileNotFoundError` in `data/raw`: check the file names above.
- `pyarrow` error: `pip install pyarrow`.
- Out of memory: close other programs. Step 3 peaks at about 2 GB.

## Layout
`data/` raw and processed data | `src/` code by task | `notebooks/` one per RQ | `app/` Streamlit dashboard | `reports/` figures, tables, paper drafts | `tests/` automated checks