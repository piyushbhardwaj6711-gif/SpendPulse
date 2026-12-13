"""Metrics, model explanations and scenario analysis without Streamlit state."""

import sqlite3
from contextlib import closing

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

from .scoring import FEATURES, validate


def segments(frame, dimension):
    if dimension not in {"Contract", "InternetService", "PaymentMethod", "Tenure"}:
        raise ValueError("Unknown segment")
    key = (
        pd.cut(
            frame.tenure, [-1, 12, 36, np.inf], labels=["0–12 months", "13–36 months", "37+ months"]
        )
        if dimension == "Tenure"
        else frame[dimension]
    )
    with closing(sqlite3.connect(":memory:")) as db:
        frame[["Risk", "Exposure", "MonthlyCharges"]].assign(segment=key.astype(str)).to_sql(
            "portfolio", db, index=False
        )
        return pd.read_sql_query(
            """
            SELECT segment, COUNT(*) AS customers, AVG(Risk) AS risk,
                   SUM(MonthlyCharges) AS charges, SUM(Exposure) AS exposure
            FROM portfolio GROUP BY segment ORDER BY exposure DESC, segment
        """,
            db,
        )


def threshold_stats(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def distribution_shift(train, sample):
    """Total variation distance on business categories and fixed numeric bins."""
    distances = {}
    for col in ("Contract", "InternetService", "PaymentMethod", "tenure", "MonthlyCharges"):

        def shares(frame):
            v = frame[col]
            if col in ("tenure", "MonthlyCharges"):
                edges = [0, 6, 12, 24, 48, 72] if col == "tenure" else [20, 40, 60, 80, 100, 120]
                v = pd.cut(v, [-np.inf, *edges, np.inf])
            return v.value_counts(normalize=True)

        distances[col] = shares(train).sub(shares(sample), fill_value=0).abs().sum() / 2
    return pd.Series(distances).sort_values(ascending=False)


def contributions(bundle, raw):
    """Group one-hot contributions back to raw features for a single profile."""
    pipeline = bundle["pipeline"]
    if hasattr(pipeline, "calibrated_classifiers_"):
        pipeline = pipeline.calibrated_classifiers_[0].estimator
    prep, model = pipeline[0], pipeline[1]
    x = prep.transform(validate(raw))
    if hasattr(model, "coef_"):
        # Exact interventional Linear SHAP for an additive logit, in log-odds.
        mean = bundle["background"].mean(axis=0)
        values = (x[0] - mean) * model.coef_[0]
        base = float(mean @ model.coef_[0] + model.intercept_[0])
        units = "log-odds"
    else:
        import shap

        explanation = shap.TreeExplainer(model)(x)[0]
        if explanation.values.ndim == 2:
            explanation = explanation[:, 1]
        values, base = explanation.values, float(explanation.base_values)
        units = "probability" if hasattr(model, "estimators_") else "log-odds"
    groups = {col: 0.0 for col in FEATURES}
    for name, v in zip(prep.get_feature_names_out(), values):
        groups[name.split("_", 1)[0]] += v
    return pd.Series(groups).sort_values(key=abs, ascending=False), base, units


def suggestions(row):
    ideas = []
    if row.Contract == "Month-to-month":
        ideas.append(
            "Compare an annual contract with the current monthly plan. Check that the customer wants a longer commitment."
        )
    if row.TechSupport == "No":
        ideas.append("Offer a support check-in and ask about unresolved service issues.")
    if row.tenure <= 6:
        ideas.append("Schedule an onboarding call to review the first bills and service setup.")
    if row.MonthlyCharges >= 80:
        ideas.append("Review usage and check whether a lower-cost plan fits.")
    return ideas or ["Ask about recent service quality and plan fit before proposing a change."]


def compare_strategies(df, count, cost, effect):
    # Expected outcome for uniformly random selection, not one noisy draw.
    values = {
        "Random selection": df.Exposure.mean() * count,
        "Highest risk": df.nlargest(count, "Risk").Exposure.sum(),
        "Highest exposure": df.nlargest(count, "Exposure").Exposure.sum(),
    }
    return pd.Series(values) * effect - count * cost
