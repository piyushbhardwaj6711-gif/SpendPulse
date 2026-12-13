"""Raw Telco inputs, validation and portfolio scoring shared by training and UI."""

from pathlib import Path
import csv
import io
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS = ROOT / "models"
SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
YES_NO = ["No", "Yes"]
ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": YES_NO + ["No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{col: YES_NO + ["No internet service"] for col in ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
FEATURES = NUMERIC + ["SeniorCitizen"] + list(OPTIONS)
MAX_ROWS = 25000


def parse_upload(contents):
    if not contents or len(contents) > 12 * 1024 * 1024:
        raise ValueError("Choose a nonempty UTF-8 CSV or TSV up to 12 MB.")
    if b"\x00" in contents:
        raise ValueError("Save the file as UTF-8 without null characters.")
    text = contents.decode("utf-8-sig")
    sep = "\t" if "\t" in text.partition("\n")[0] else ","
    try:
        reader = csv.reader(io.StringIO(text), delimiter=sep, strict=True)
        headers = next(reader, [])
        if len(headers) != len(set(headers)) or not headers:
            raise ValueError("Column names must be present and unique.")
        for i, row in enumerate(reader, 1):
            if i > MAX_ROWS:
                raise ValueError(f"Limit uploads to {MAX_ROWS:,} rows.")
            if len(row) != len(headers):
                raise ValueError(f"Unexpected number of fields on data row {i}.")
    except csv.Error as e:
        raise ValueError("Malformed file. Check quoting and delimiters.") from e
    # Exclude unrelated personal information and any previous model output.
    return pd.read_csv(
        io.StringIO(text),
        sep=sep,
        keep_default_na=False,
        dtype="string",
        usecols=lambda col: col in FEATURES + ["customerID"],
    )


def validate(frame):
    if not frame.columns.is_unique:
        raise ValueError("Column names must be unique.")
    missing = sorted(set(FEATURES) - set(frame))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Please include at least one customer.")
    x = frame[FEATURES].copy()
    for col in NUMERIC + ["SeniorCitizen"]:
        raw = x[col].astype("string").str.strip().replace("", pd.NA)
        values = pd.to_numeric(raw, errors="coerce").astype(float)
        invalid = ~np.isfinite(values) | (values < 0) | (values > 1e9)
        if col == "TotalCharges":
            invalid &= raw.notna()
        if col == "tenure":
            invalid |= values.mod(1).ne(0)
        if col == "SeniorCitizen":
            invalid |= ~values.isin([0, 1])
        if invalid.any():
            raise ValueError(f"Invalid {col} on data row {invalid.to_numpy().argmax() + 1}.")
        x[col] = values
    for col, allowed in OPTIONS.items():
        x[col] = x[col].astype("string").str.strip()
        invalid = ~x[col].isin(allowed)
        if invalid.any():
            raise ValueError(
                f"Invalid {col} on data row {invalid.to_numpy().argmax() + 1}. "
                f"Use {', '.join(allowed)}."
            )
    for col in ADDONS:
        if (x[col].eq("No internet service") != x.InternetService.eq("No")).any():
            raise ValueError(
                f"{col} must match InternetService. Use 'No internet service' only for no internet."
            )
    if (x.MultipleLines.eq("No phone service") != x.PhoneService.eq("No")).any():
        raise ValueError("MultipleLines must match PhoneService.")
    return x


def split_data():
    data = pd.read_csv(DATA, sep=None, engine="python")
    return train_test_split(data, test_size=0.2, random_state=SEED, stratify=data.Churn)


def score(pipeline, frame):
    x = validate(frame)
    result = x.copy()
    if "customerID" in frame:
        result.insert(0, "customerID", frame["customerID"])
    if "customerID" not in result:
        result.insert(0, "customerID", [f"Row {i+1}" for i in range(len(frame))])
    ids = result.customerID.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Provide a unique, nonempty customerID per row or omit that column.")
    result["customerID"] = ids
    result["Risk"] = pipeline.predict_proba(x)[:, 1]
    result["Risk_Level"] = np.select(
        [result.Risk < 0.35, result.Risk < 0.65], ["Low", "Medium"], default="High"
    )
    result["Exposure"] = result.Risk * result.MonthlyCharges
    return result.sort_values("Exposure", ascending=False, kind="stable").reset_index(drop=True)


def optimize(portfolio, budget, cost, capacity, effectiveness):
    """Exact for uniform contact costs and a constant fraction of loss avoided."""
    if (
        not np.isfinite([budget, cost, capacity, effectiveness]).all()
        or budget < 0
        or cost <= 0
        or capacity < 0
        or not 0 <= effectiveness <= 1
    ):
        raise ValueError("Invalid campaign assumptions.")
    ranked = portfolio.copy()
    ranked["ExpectedBenefit"] = ranked.Exposure * effectiveness
    ranked["NetBenefit"] = ranked.ExpectedBenefit - cost
    limit = min(int(capacity), int(Decimal(str(budget)) // Decimal(str(cost))))
    return (
        ranked[ranked.NetBenefit > 0]
        .sort_values("NetBenefit", ascending=False, kind="stable")
        .head(limit)
    )


def export_csv(df):
    out = df.rename(columns={"Risk": "Churn_Probability", "Exposure": "Revenue_at_risk"}).copy()
    out["Churn_Probability"] = (df.Risk * 100).round(3)
    # Neutralize spreadsheet formulas in user-supplied identifiers.
    out["customerID"] = out.customerID.map(
        lambda s: "'" + s if s.startswith(("=", "+", "-", "@")) else s
    )
    return out.to_csv(index=False, float_format="%.6f")
