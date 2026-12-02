# Gabay - A Streamlit Dashboard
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
`requirements.txt`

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
- `flemms_2024_v1_metadata(dictionary).xlsx`

**3. Build the data and indices** (2-3 minutes)
```
python -m scripts.run_pipeline
```
Expect: 468,643 rows with weighted shares `[3.8, 3.1, 22.3, 70.8]`, then 163,655 households for each index.
Creates `data/processed/analysis.parquet`, `wealth.parquet`, `digital.parquet`, and the `data_*` tables and graphs in `reports/`.

**4. Run the notebooks for RQ1 and RQ3** (Run All): `01_data_audit`, `02_weighted_profile_rq1`,
`03_wealth_index`, `06_digital_association_rq3` (about 10 minutes).

**5. Train the RQ2 models**
```
python -m src.models.train
```
Tuning takes about 25 minutes (lead's machine: logistic regression 0.5, random forest 6.5, XGBoost 11, MLP 7 minutes), plus a few minutes of final fitting.
Options: `--trials N` (tuning trials per model, default 20) and `--quick` (10% test run that writes `quick_` files; delete them afterwards).
Creates `models/rq2_probs.npz`, `models/best_model.joblib` and `reports/tables/rq2_best_params.csv`.
Steps 3 and 5 together: `python -m scripts.run_pipeline --train`.

**6. Run the notebooks for RQ2** (Run All): `04_model_comparison_rq2` (about 2 minutes), then
`05_economic_ablation_rq2` (about 15 minutes). Rerun both whenever step 5 is rerun.

**7. Export the files the app needs**
```
python -m src.export.export_app_artifacts
```
Creates `app/artifacts/`: `model.joblib`, `feature_schema.json`, `area_estimates.csv`, `sample_unseen_data.csv`.
The script ends with a check that it reproduces the saved test predictions ("recipe check passed").
Without the dictionary file in `data/raw/`, the schema falls back to raw codes instead of readable labels.

## Web app
A dashboard for ALS, DepEd and LGU planners: which areas to prioritize, and which profiles to flag
for a follow-up literacy assessment. Results are a prioritization score, not a diagnosis.

**Run it** (from the repo root, after steps 1 and 7 above)
```
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
streamlit run app/app.py
```
It opens at `http://localhost:8501`. Stop it with Ctrl+C. The app reads only `app/artifacts/`,
`app/assets/` and `reports/` (no raw data) and works offline.

**Pages**
- **Priority Areas (RQ1)**
  - Regions ranked by rate or by headcount, with 95% confidence intervals and plausible rank ranges
  - Four levels: share of illiterate, low-literate, basic but not functional and functional per region
  - Rate vs headcount: separates high-rate regions from regions with many people affected
  - Map of the regions, and a table that can be downloaded as CSV
  - Compare: pick 2 to 6 regions to test whether their rates really differ, with a CSV download
- **Risk Estimator (RQ2)**
  - Enter one profile (age, sex, education, region, assets, employment, 4Ps, digital access)
  - Shows calibrated probabilities for the four levels, a risk tier and the top 3 reasons
- **Batch Scoring (RQ2)**
  - Upload a CSV (template and sample file provided) for predictions, risk tiers and an area summary
  - If the file has `FLLEVEL`, also shows macro-F1, accuracy, kappa, AUC and a confusion matrix
- **Model Card**: data, intended use, model comparison, per-class, calibration, subgroup and
  province hold-out results, and limitations
- **Insights**: how literacy relates to wealth and digital access (associations, not causes)

Risk tier cut-offs can be changed in the sidebar.

## Files by research question
| | Code | Notebook | Outputs in `reports/` |
|---|---|---|---|
| Data | `src/data/*`, `src/features/build_features.py` | 01 | `data_*` tables and graphs |
| RQ1 | `src/analysis/weighted_estimates.py` | 02 | `rq1_*` |
| RQ3 | `src/features/wealth_index.py`, `digital_index.py`, `src/analysis/association.py` | 03, 06 | `wealth_quintile_*`, `rq3_*` |
| RQ2 | `src/models/*`, `src/evaluation/*` | 04, 05 | `rq2_*` |
| App | `src/export/export_app_artifacts.py` | | `app/artifacts/` |

## Using the data and models in code
```python
from src.features.build_features import load, get_xy, encode, with_indices
df = load()                                   # with_indices(df) adds the wealth and digital indices
X_tr, y_tr, w_tr = get_xy(df, "C", "train")   # feature set "A", "B" or "C"
# subsets: train, val, test, prov_train, prov_val, prov_test
```
Models are defined in `src/models/` and trained with `fit` and `proba` from `src/models/train.py`.
Tuned settings are in `reports/tables/rq2_best_params.csv` (`load_params()` reads them).

**Scoring in the app**
```python
import joblib, pandas as pd
from src.export.export_app_artifacts import predict
bundle = joblib.load("app/artifacts/model.joblib")
rows = pd.read_csv("app/artifacts/sample_unseen_data.csv")
probs, risk = predict(bundle, rows)   # 4 class probabilities; calibrated risk of being below functional literacy
```
Build the input form from `app/artifacts/feature_schema.json`. Leave unknown answers blank.
Use the same library versions as `requirements.txt`. Present results as a prioritization score, not a diagnosis.

## Project rules
- Population estimates (RQ1, RQ3) use the `weight` column. Models train with balanced class weights.
- Class predictions use per-class multipliers tuned on `val` (`tune_weights`, applied with `reweight`).
- Tune on `val`. The winner is chosen on validation macro-F1. Open `test` only for final results.
- Never use the literacy-defining columns as predictors (`src/data/splits.py` checks this).
- Splits are by household, so no household appears in two sets.
- Work on your own branch and merge through a reviewed merge request.

## Troubleshooting
- `No module named 'src'`: run from the repo root with `python -m ...`.
- `FileNotFoundError` in `data/raw`: check the file names above.
- `pyarrow`, `torch` or `openpyxl` missing: `pip install -r requirements.txt`.
- `cannot unpack non-iterable NoneType` in `train.py`: `get_xy` in `build_features.py` is missing its final `return` line.
- XGBoost "Category index ... floating point dtype": `get_xy` is missing the `.astype(int)` in the categorical loop.
- `KeyError` or a missing parquet in notebooks 03, 05 or 06: step 3 has not been run.
- Notebook cannot find `data/...`: the first (repo-root) cell is missing.
- "app recipe does not match the saved predictions" in step 7: `models/best_model.joblib` and `rq2_probs.npz` come from different training runs; rerun step 5.
- `feature_schema.json` shows raw codes: the dictionary file is missing from `data/raw/`.
- Out of memory: close other programs. Step 3 peaks at about 2 GB.
