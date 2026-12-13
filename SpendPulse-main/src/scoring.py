"""Raw Telco inputs, validation and portfolio scoring shared by training and UI."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS = ROOT / "models"
SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
YES_NO = ["No", "Yes"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO, "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": YES_NO + ["No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{col: YES_NO + ["No internet service"] for col in ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}
FEATURES = NUMERIC + ["SeniorCitizen"] + list(OPTIONS)


def validate(frame):
    missing = sorted(set(FEATURES) - set(frame))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Please include at least one customer.")
    x = frame[FEATURES].copy()
    for col in NUMERIC + ["SeniorCitizen"]:
        raw = x[col].astype("string").str.strip().replace("", pd.NA)
        values = pd.to_numeric(raw, errors="coerce").astype(float)
        invalid = ~np.isfinite(values) | (values < 0)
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
            raise ValueError(f"Invalid {col} on data row {invalid.to_numpy().argmax() + 1}. "
                             f"Use {', '.join(allowed)}.")
    for col in ADDONS:
        if (x[col].eq("No internet service") != x.InternetService.eq("No")).any():
            raise ValueError(f"{col} must match InternetService. Use 'No internet service' only for no internet.")
    if (x.MultipleLines.eq("No phone service") != x.PhoneService.eq("No")).any():
        raise ValueError("MultipleLines must match PhoneService.")
    return x


def split_data():
    data = pd.read_csv(DATA, sep=None, engine="python")
    return train_test_split(data, test_size=0.2, random_state=SEED, stratify=data.Churn)


def score(pipeline, frame):
    x = validate(frame)
    result = frame.copy()
    if "customerID" not in result:
        result.insert(0, "customerID", [f"Row {i+1}" for i in range(len(frame))])
    ids = result.customerID.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Provide a unique, nonempty customerID per row or omit that column.")
    result["customerID"] = ids
    result["MonthlyCharges"] = x.MonthlyCharges
    result["Contract"] = x.Contract
    result["InternetService"] = x.InternetService
    result["tenure"] = x.tenure
    result["Risk"] = pipeline.predict_proba(x)[:, 1]
    result["Risk_Level"] = np.select([result.Risk < .35, result.Risk < .65],
                                     ["Low", "Medium"], default="High")
    result["Exposure"] = result.Risk * result.MonthlyCharges
    return result.sort_values("Exposure", ascending=False, kind="stable").reset_index(drop=True)


def optimize(portfolio, budget, cost, capacity, effectiveness):
    """Exact for uniform contact costs and a constant fraction of loss avoided."""
    if budget < 0 or cost <= 0 or capacity < 0 or not 0 <= effectiveness <= 1:
        raise ValueError("Invalid campaign assumptions.")
    ranked = portfolio.copy()
    ranked["ExpectedBenefit"] = ranked.Exposure * effectiveness
    ranked["NetBenefit"] = ranked.ExpectedBenefit - cost
    limit = min(int(capacity), int(budget // cost))
    return (ranked[ranked.NetBenefit > 0].sort_values("NetBenefit", ascending=False,
                                                       kind="stable").head(limit))
