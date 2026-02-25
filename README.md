# NYC Parking Risk Predictor

End-to-end machine learning web application that predicts street parking ticket intensity for NYC context (borough, precinct, street, hour, weekday, month), classifies risk bands, and suggests safer street alternatives.

This repository includes:
1. A full model training pipeline (`train_model.py`)
2. A Flask web app (`app.py`)
3. HTML UI template (`templates/index.html`)
4. Generated model artifacts (`artifacts/`)

## 1. Problem Statement

Urban drivers struggle to estimate parking enforcement risk before parking. Public datasets contain historical violations, but they are not directly actionable at decision time.

This project transforms historical violation records into a predictive risk signal that helps answer:
1. How risky is this street/time for parking tickets?
2. Are there safer nearby alternatives in the same context?

## 2. Solution Summary

The application learns ticket intensity patterns from NYC violation history and serves predictions through a local web interface.

High-level workflow:
1. Ingest multiple fiscal-year CSV files
2. Clean and standardize location/time fields
3. Aggregate violations into context-level counts
4. Train a regression model to predict `ticket_count`
5. Save artifacts and quantile thresholds
6. Serve form-based predictions and safer alternatives via Flask

## 3. Framework and Architecture

### 3.1 Architecture (runtime)
1. Browser submits a parking context form
2. Flask receives request and builds feature row
3. Pre-trained sklearn pipeline predicts intensity score
4. App maps score to risk label using quantiles
5. App queries lookup table for lower-intensity alternatives
6. UI renders prediction, risk band, and alternatives

### 3.2 Training architecture
1. Read large CSV files in chunks
2. Parse and normalize key columns:
   - `Issue Date`
   - `Violation Time`
   - `Violation County`
   - `Violation Precinct`
   - `Street Name`
3. Engineer features:
   - `borough`
   - `precinct`
   - `street`
   - `hour`
   - `day_of_week`
   - `month`
4. Group by feature tuple and count records as target (`ticket_count`)
5. Train/test split (80/20)
6. Fit sklearn pipeline:
   - `OneHotEncoder` for categorical features
   - `StandardScaler` for numeric features
   - `Ridge` regressor
7. Evaluate using MAE
8. Save model + quantiles + borough list + lookup CSV

## 4. Training Model Details

### 4.1 Model type
1. **Algorithm**: Ridge Regression (`sklearn.linear_model.Ridge`)
2. **Task**: Regression (predict violation intensity count)
3. **Why Ridge**:
   - Works well with high-dimensional one-hot features
   - Stable and fast baseline
   - Good for sparse categorical expansions

### 4.2 Input feature set
1. Categorical:
   - `borough`
   - `street`
   - `day_of_week`
2. Numeric:
   - `precinct`
   - `hour`
   - `month`

### 4.3 Target
1. `ticket_count`: grouped count of violations for each context tuple

### 4.4 Metrics
1. MAE (mean absolute error) on holdout split
2. Training script prints:
   - records used
   - validation MAE

### 4.5 Risk classification logic
Predicted numeric score is bucketed by quantiles from training data:
1. `<= q25`: Very Low
2. `<= q50`: Low
3. `<= q75`: Moderate
4. `> q75`: High

## 5. Repository Structure

```text
.
├── app.py                        # Flask web app and prediction endpoint
├── train_model.py                # Data processing + model training + artifact export
├── requirements.txt              # Python dependencies
├── templates/
│   └── index.html                # Single-page UI for inputs and results
├── artifacts/                    # Output folder for trained artifacts
│   ├── parking_violation_model.joblib      (generated)
│   └── street_intensity_lookup.csv         (generated)
└── README.md                     # Project documentation
```

## 6. Detailed Data Pipeline

### Step 1: Load source files
Default training files in `train_model.py`:
1. FY2014
2. FY2015
3. FY2016
4. FY2017
5. FY2021

Each file is read in chunks (`chunksize=250000`) to reduce memory pressure.

### Step 2: Parse and clean
1. Parse `Issue Date` -> datetime
2. Parse `Violation Time` (12-hour with A/P suffix) -> `hour` (0-23)
3. Normalize county code/text to borough name
4. Normalize street text (uppercase, trim, fallback `UNKNOWN`)
5. Convert precinct to integer
6. Drop invalid rows with missing essential fields

### Step 3: Feature engineering
1. `day_of_week = Issue Date.day_name()`
2. `month = Issue Date.month`

### Step 4: Aggregate
Group by:
1. borough
2. precinct
3. street
4. hour
5. day_of_week
6. month

Target:
1. count rows in each group -> `ticket_count`

### Step 5: Train and evaluate
1. Split into train/test
2. Fit pipeline
3. Compute MAE

### Step 6: Save artifacts
1. `artifacts/parking_violation_model.joblib` containing:
   - sklearn pipeline model
   - quantiles (`q25`, `q50`, `q75`)
   - borough list for UI dropdown
2. `artifacts/street_intensity_lookup.csv` for safer street suggestions

## 7. Inference Flow in Flask App

### 7.1 Startup
1. Read model artifact path from `PARKING_MODEL_PATH` (default under `artifacts/`)
2. Read lookup path from `PARKING_LOOKUP_PATH`
3. Load model + lookup CSV at startup
4. If missing, app shows setup error in UI

### 7.2 On prediction request
1. Read form fields:
   - borough
   - precinct
   - street
   - hour
   - day_of_week
   - month
2. Build one-row pandas DataFrame
3. Predict with model
4. Clamp negative predictions to `0.0`
5. Classify risk from quantiles
6. Fetch safer alternatives from lookup table in same context
7. Render results in HTML

## 8. Safer Alternatives Logic

Function `safer_streets(...)` filters lookup rows by:
1. borough
2. precinct
3. hour
4. day_of_week
5. month

Then:
1. Sort by lowest `ticket_count`
2. Return top `N` (default 5)

This gives lower-risk options for the same time/area pattern.

## 9. API/UI Behavior

This is a server-rendered web UI, not a JSON REST API app.

Routes:
1. `GET /` -> form page
2. `POST /` -> prediction + alternatives rendered on same page

UI includes:
1. Input form with required fields
2. Prediction card with intensity and risk
3. Alternative streets table
4. Setup error panel if artifacts missing

## 10. Setup and Run (From Scratch)

### 10.1 Prerequisites
1. Python 3.9+ recommended
2. Source CSV files available at paths used by training script, or pass custom paths

### 10.2 Install
```bash
cd "/Users/akashparthe/Desktop/Git Demo/Prodhack/prodhack_repo"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 10.3 Train model artifacts
```bash
python train_model.py
```

### 10.4 Run app
```bash
python app.py
```

Open:
1. `http://127.0.0.1:5000`

## 11. Custom Training Command

Use your own file list:
```bash
python train_model.py --data-files "/path/fy2019.csv" "/path/fy2020.csv" --output-dir artifacts
```

## 12. Environment Variables

Optional runtime overrides:
1. `PARKING_MODEL_PATH` (default `artifacts/parking_violation_model.joblib`)
2. `PARKING_LOOKUP_PATH` (default `artifacts/street_intensity_lookup.csv`)

Example:
```bash
export PARKING_MODEL_PATH="artifacts/parking_violation_model.joblib"
export PARKING_LOOKUP_PATH="artifacts/street_intensity_lookup.csv"
python app.py
```

## 13. Limitations

1. Predicts risk proxy (`ticket_count` intensity), not true legal availability.
2. No geospatial coordinates in model features, so no block-level map rendering.
3. Street naming inconsistencies can still affect grouping quality.
4. No live enforcement feed; predictions are historical-pattern based.
5. Input validation is basic; production hardening needed.

## 14. Next Improvements

1. Add latitude/longitude geocoding for richer spatial features.
2. Add holiday/event/weather features to improve temporal accuracy.
3. Evaluate advanced models (GBM/XGBoost/CatBoost) against Ridge baseline.
4. Add model versioning, experiment tracking, and drift monitoring.
5. Expose JSON API endpoints for external clients/mobile apps.
6. Add tests for training, artifact loading, and prediction contract.

## 15. Troubleshooting

### Error: model artifact not found
Run:
```bash
python train_model.py
```

### Error: lookup CSV not found
Run:
```bash
python train_model.py
```

### Training loads zero data
1. Verify CSV file paths
2. Ensure expected columns exist:
   - `Issue Date`
   - `Violation Time`
   - `Violation County`
   - `Violation Precinct`
   - `Street Name`

### Poor predictions for rare streets
Rare categories are expected to be noisy. Add more years, normalize street aliases, or back off to broader geographic features.
