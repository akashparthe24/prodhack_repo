import os
from typing import Dict, List

import joblib
import pandas as pd
from flask import Flask, render_template, request


ARTIFACT_PATH = os.environ.get("PARKING_MODEL_PATH", "artifacts/parking_violation_model.joblib")
LOOKUP_PATH = os.environ.get("PARKING_LOOKUP_PATH", "artifacts/street_intensity_lookup.csv")

app = Flask(__name__)


def load_artifacts() -> Dict:
    if not os.path.exists(ARTIFACT_PATH):
        raise FileNotFoundError(
            f"Model artifact not found at {ARTIFACT_PATH}. Run train_model.py first."
        )
    if not os.path.exists(LOOKUP_PATH):
        raise FileNotFoundError(
            f"Lookup CSV not found at {LOOKUP_PATH}. Run train_model.py first."
        )

    artifact = joblib.load(ARTIFACT_PATH)
    lookup_df = pd.read_csv(LOOKUP_PATH)
    artifact["lookup_df"] = lookup_df
    return artifact


ARTIFACTS = None
LOAD_ERROR = None

try:
    ARTIFACTS = load_artifacts()
except Exception as exc:
    LOAD_ERROR = str(exc)


def classify_risk(score: float, quantiles: Dict[str, float]) -> str:
    if score <= quantiles["q25"]:
        return "Very Low"
    if score <= quantiles["q50"]:
        return "Low"
    if score <= quantiles["q75"]:
        return "Moderate"
    return "High"


def safer_streets(
    lookup_df: pd.DataFrame,
    borough: str,
    precinct: int,
    hour: int,
    day_of_week: str,
    month: int,
    limit: int = 5,
) -> List[Dict]:
    filtered = lookup_df[
        (lookup_df["borough"] == borough)
        & (lookup_df["precinct"] == precinct)
        & (lookup_df["hour"] == hour)
        & (lookup_df["day_of_week"] == day_of_week)
        & (lookup_df["month"] == month)
    ]

    if filtered.empty:
        return []

    result = filtered.sort_values("ticket_count", ascending=True).head(limit)
    return result[["street", "ticket_count"]].to_dict(orient="records")


@app.route("/", methods=["GET", "POST"])
def index():
    day_options = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    if LOAD_ERROR:
        return render_template("index.html", load_error=LOAD_ERROR, boroughs=[], days=day_options)

    boroughs = ARTIFACTS["boroughs"]
    quantiles = ARTIFACTS["quantiles"]

    prediction = None
    risk = None
    alternatives = []
    form_data = {
        "borough": boroughs[0] if boroughs else "Manhattan",
        "precinct": 1,
        "street": "BROADWAY",
        "hour": 12,
        "day_of_week": "Monday",
        "month": 1,
    }

    if request.method == "POST":
        form_data = {
            "borough": request.form.get("borough", form_data["borough"]),
            "precinct": int(request.form.get("precinct", "1")),
            "street": request.form.get("street", "UNKNOWN").strip().upper() or "UNKNOWN",
            "hour": int(request.form.get("hour", "12")),
            "day_of_week": request.form.get("day_of_week", "Monday"),
            "month": int(request.form.get("month", "1")),
        }

        features = pd.DataFrame([form_data])
        score = float(ARTIFACTS["model"].predict(features)[0])
        score = max(score, 0.0)

        prediction = round(score, 2)
        risk = classify_risk(score, quantiles)

        alternatives = safer_streets(
            ARTIFACTS["lookup_df"],
            borough=form_data["borough"],
            precinct=form_data["precinct"],
            hour=form_data["hour"],
            day_of_week=form_data["day_of_week"],
            month=form_data["month"],
        )

    return render_template(
        "index.html",
        boroughs=boroughs,
        days=day_options,
        prediction=prediction,
        risk=risk,
        alternatives=alternatives,
        form_data=form_data,
        load_error=None,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
