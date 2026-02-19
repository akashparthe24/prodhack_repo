# Parking Predictor (Flask + ML)

This project trains a machine learning model from NYC parking violation datasets and serves predictions on `localhost`.

The app predicts **parking violation intensity** (ticket risk) for a location and time. Lower intensity means safer parking conditions.

## 1) Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train model

```bash
python train_model.py
```

By default, it uses these files:
- `/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2014__August_2013___June_2014_.csv`
- `/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2015.csv`
- `/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2016.csv`
- `/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2017.csv`
- `/Users/akashparthe/Downloads/archive/Parking_Violations_Issued_-_Fiscal_Year_2021.csv`

Artifacts are saved to `artifacts/`.

## 3) Run website on localhost

```bash
python app.py
```

Then open:
- `http://127.0.0.1:5000`

## Optional: custom CSV list

```bash
python train_model.py --data-files "/path/file1.csv" "/path/file2.csv" --output-dir artifacts
```

## Notes
- This dataset does not contain direct "free parking spot" labels. The model estimates **ticket risk**, which is a practical proxy for parking safety.
- If model files are missing, the app will show a setup error until training is completed.
