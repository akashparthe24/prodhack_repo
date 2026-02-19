import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATASETS = [
    "/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2014__August_2013___June_2014_.csv",
    "/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2015.csv",
    "/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2016.csv",
    "/Users/akashparthe/Downloads/archive-2/Parking_Violations_Issued_-_Fiscal_Year_2017.csv",
    "/Users/akashparthe/Downloads/archive/Parking_Violations_Issued_-_Fiscal_Year_2021.csv",
]

NEEDED_COLUMNS = [
    "Issue Date",
    "Violation Time",
    "Violation County",
    "Violation Precinct",
    "Street Name",
]

COUNTY_TO_BOROUGH: Dict[str, str] = {
    "K": "Brooklyn",
    "BK": "Brooklyn",
    "B": "Bronx",
    "BX": "Bronx",
    "MN": "Manhattan",
    "NY": "Manhattan",
    "Q": "Queens",
    "QN": "Queens",
    "QNS": "Queens",
    "R": "Staten Island",
    "SI": "Staten Island",
}


@dataclass
class TrainingResult:
    model: Pipeline
    grouped_data: pd.DataFrame
    metrics: Dict[str, float]


def parse_violation_time(value: object) -> Optional[int]:
    if pd.isna(value):
        return None

    text = str(value).strip().upper().replace(":", "")
    if len(text) < 2:
        return None

    suffix = text[-1] if text[-1] in {"A", "P"} else None
    digits = text[:-1] if suffix else text

    if not digits.isdigit() or len(digits) < 3:
        return None

    hours = int(digits[:-2])
    minutes = int(digits[-2:])

    if hours < 1 or hours > 12 or minutes < 0 or minutes > 59:
        return None

    if suffix == "A":
        hours = 0 if hours == 12 else hours
    elif suffix == "P":
        hours = 12 if hours == 12 else hours + 12

    return hours


def normalize_borough(value: object) -> str:
    if pd.isna(value):
        return "Unknown"

    key = str(value).strip().upper()
    if key in COUNTY_TO_BOROUGH:
        return COUNTY_TO_BOROUGH[key]

    if key.startswith("MAN"):
        return "Manhattan"
    if key.startswith("BROO"):
        return "Brooklyn"
    if key.startswith("BRON"):
        return "Bronx"
    if key.startswith("QUE"):
        return "Queens"
    if "STAT" in key:
        return "Staten Island"

    return "Unknown"


def load_rows(path: str, chunksize: int = 250_000) -> List[pd.DataFrame]:
    chunks: List[pd.DataFrame] = []
    usecols = lambda col: col in NEEDED_COLUMNS

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        missing = [col for col in NEEDED_COLUMNS if col not in chunk.columns]
        for col in missing:
            chunk[col] = np.nan

        chunk = chunk.loc[:, NEEDED_COLUMNS].copy()
        chunk = chunk.assign(
            **{
                "Issue Date": pd.to_datetime(chunk["Issue Date"], errors="coerce"),
                "hour": chunk["Violation Time"].map(parse_violation_time),
                "borough": chunk["Violation County"].map(normalize_borough),
                "street": (
                    chunk["Street Name"]
                    .fillna("UNKNOWN")
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .replace({"": "UNKNOWN"})
                ),
                "precinct": pd.to_numeric(chunk["Violation Precinct"], errors="coerce"),
            }
        )

        chunk = chunk.dropna(subset=["Issue Date", "hour", "precinct"]).copy()
        chunk = chunk.assign(
            precinct=chunk["precinct"].astype(int),
            day_of_week=chunk["Issue Date"].dt.day_name(),
            month=chunk["Issue Date"].dt.month.astype(int),
        )

        prepared = chunk.loc[:, ["borough", "precinct", "street", "hour", "day_of_week", "month"]].copy()
        chunks.append(prepared)

    return chunks


def build_training_data(files: List[str]) -> pd.DataFrame:
    collected: List[pd.DataFrame] = []

    for file in files:
        if not os.path.exists(file):
            print(f"[WARN] File not found, skipping: {file}")
            continue

        print(f"[INFO] Reading: {file}")
        collected.extend(load_rows(file))

    if not collected:
        raise RuntimeError("No valid data was loaded. Check CSV paths.")

    merged = pd.concat(collected, ignore_index=True)
    grouped = (
        merged.groupby(["borough", "precinct", "street", "hour", "day_of_week", "month"])  # type: ignore[arg-type]
        .size()
        .reset_index(name="ticket_count")
    )

    # Remove very sparse street keys to reduce noise.
    grouped = grouped[grouped["street"].str.len() >= 3]

    return grouped


def train_model(grouped: pd.DataFrame) -> TrainingResult:
    feature_cols = ["borough", "precinct", "street", "hour", "day_of_week", "month"]
    target_col = "ticket_count"

    X = grouped[feature_cols]
    y = grouped[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_features = ["borough", "street", "day_of_week"]
    numeric_features = ["precinct", "hour", "month"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    metrics = {
        "mae": float(mae),
        "records_used": int(len(grouped)),
    }

    return TrainingResult(model=model, grouped_data=grouped, metrics=metrics)


def save_artifacts(result: TrainingResult, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    quantiles = result.grouped_data["ticket_count"].quantile([0.25, 0.5, 0.75]).to_dict()
    boroughs = sorted(result.grouped_data["borough"].dropna().unique().tolist())

    artifact = {
        "model": result.model,
        "quantiles": {
            "q25": float(quantiles.get(0.25, 0.0)),
            "q50": float(quantiles.get(0.5, 0.0)),
            "q75": float(quantiles.get(0.75, 0.0)),
        },
        "boroughs": boroughs,
    }

    joblib.dump(artifact, os.path.join(output_dir, "parking_violation_model.joblib"))
    result.grouped_data.to_csv(os.path.join(output_dir, "street_intensity_lookup.csv"), index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train parking violation intensity model")
    parser.add_argument(
        "--data-files",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="One or more CSV files to include in training",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory for trained model and lookup data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grouped = build_training_data(args.data_files)
    result = train_model(grouped)
    save_artifacts(result, args.output_dir)

    print("[INFO] Training complete")
    print(f"[INFO] Rows used for modeling: {result.metrics['records_used']}")
    print(f"[INFO] Validation MAE: {result.metrics['mae']:.4f}")
    print(f"[INFO] Artifacts written to: {args.output_dir}")


if __name__ == "__main__":
    main()
