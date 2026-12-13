"""Profile editor and paired, non-causal model scenarios."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .analytics import contributions, suggestions
from .dashboard import TEAL, CORAL, chart, metrics
from .scoring import ADDONS, OPTIONS, FEATURES, score

FRIENDLY = {
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "tenure": "Tenure",
    "PaymentMethod": "Payment method",
    "InternetService": "Internet service",
    "PaperlessBilling": "Paperless billing",
    "TechSupport": "Tech support",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "DeviceProtection": "Device protection",
    "SeniorCitizen": "Senior citizen",
}


def manual():
    row = {}
    with st.container(border=True):
        a, b, c = st.columns(3)
        row["tenure"] = a.number_input("Tenure (months)", 0, 1200, 12)
        row["MonthlyCharges"] = b.number_input("Monthly charges ($)", 0.0, 100000.0, 70.0)
        row["TotalCharges"] = c.number_input(
            "Total charges ($)", 0.0, 1e8, None, placeholder="Use training median"
        )
        row["Contract"] = a.selectbox("Contract", OPTIONS["Contract"])
        row["PaymentMethod"] = b.selectbox("Payment method", OPTIONS["PaymentMethod"])
        row["InternetService"] = c.selectbox("Internet service", OPTIONS["InternetService"])
        row["PhoneService"] = a.selectbox("Phone service", OPTIONS["PhoneService"], index=1)
        row["MultipleLines"] = (
            "No phone service"
            if row["PhoneService"] == "No"
            else b.selectbox("Multiple lines", OPTIONS["MultipleLines"][:2])
        )
        row["PaperlessBilling"] = c.selectbox("Paperless billing", OPTIONS["PaperlessBilling"])
        with st.expander("Service details and demographics"):
            cols = st.columns(3)
            for i, col in enumerate(ADDONS):
                row[col] = (
                    "No internet service"
                    if row["InternetService"] == "No"
                    else cols[i % 3].selectbox(FRIENDLY[col], OPTIONS[col][:2])
                )
            for i, col in enumerate(["gender", "Partner", "Dependents"]):
                row[col] = cols[i].selectbox(col.title(), OPTIONS[col])
            row["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
        if row["tenure"] > 72 or not 18 <= row["MonthlyCharges"] <= 120:
            st.warning(
                "This profile is outside typical training ranges. Interpret the estimate cautiously."
            )
    return pd.DataFrame([row])


def explain(bundle, raw):
    values, base, units = contributions(bundle, raw)
    important = values.head(7).iloc[::-1]
    labels = [FRIENDLY.get(c, c.title()) for c in important.index]
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=important.values,
            orientation="h",
            marker_color=[CORAL if v > 0 else TEAL for v in important],
            hovertemplate="%{y} · %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#8094A8", line_width=1)
    if st.toggle("Waterfall view"):
        labels = ["Reference"] + labels + ["Other features", "Score"]
        other = values.iloc[7:].sum()
        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                y=labels,
                x=[base, *important.values, other, 0],
                measure=["absolute"] + ["relative"] * 8 + ["total"],
                increasing={"marker": {"color": CORAL}},
                decreasing={"marker": {"color": TEAL}},
                totals={"marker": {"color": "#244A70"}},
                hovertemplate="%{y} · %{x:.3f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
    chart(fig, 285, "drivers")
    st.caption(
        f"Top seven SHAP contributions in {units}. Coral increases the score and teal lowers it. "
        f"Reference value {base:.2f}. Each feature includes all its encoded categories."
    )
    with st.expander("All feature contributions"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": values.index,
                    "Value": raw.iloc[0][values.index].astype(str).values,
                    "Contribution": values.values.round(4),
                }
            ),
            hide_index=True,
        )


@st.fragment
def simulator(bundle, df):
    st.header("Customer simulator")
    left, right = st.columns([1, 1.5])
    source = left.radio(
        "Profile source",
        ["Portfolio", "Manual entry"],
        horizontal=True,
        index=0 if len(df) else 1,
        label_visibility="collapsed",
    )
    if source == "Portfolio":
        if df.empty:
            st.warning("Clear your filters or select Manual entry.")
            return
        customer = right.selectbox(
            "Customer ID", df.customerID.tolist(), label_visibility="collapsed"
        )
        raw = df.loc[df.customerID == customer, FEATURES].reset_index(drop=True)
        with st.expander("Customer profile"):
            st.dataframe(raw.T.astype(str).rename(columns={0: "Value"}))
    else:
        raw = manual()
    row = raw.iloc[0]
    orig = score(bundle["pipeline"], raw).iloc[0]
    st.caption(
        f"Current plan · {int(row.tenure)} months · {row.Contract} · "
        f"${row.MonthlyCharges:,.2f}/month · Tech support: {row.TechSupport}"
    )
    with st.container(border=True, key="case"):
        st.subheader("What if the offer changes?")
        a, b, c = st.columns(3)
        contract = a.selectbox("Proposed contract", ["Keep current"] + OPTIONS["Contract"])
        discount = b.slider("Monthly discount", 0, 50, 0, format="%d%%")
        support = c.checkbox(
            "Include tech support",
            disabled=row.TechSupport != "No",
            help="Only available for internet customers without support.",
        )
        proposed = raw.copy()
        if contract != "Keep current":
            proposed["Contract"] = contract
        proposed["MonthlyCharges"] = round(row.MonthlyCharges * (1 - discount / 100), 2)
        if support and row.TechSupport == "No":
            proposed["TechSupport"] = "Yes"
        alt = score(bundle["pipeline"], proposed).iloc[0]
        metrics(
            [
                ("Current risk", f"{orig.Risk:.1%}", "Original customer profile."),
                ("Scenario risk", f"{alt.Risk:.1%}", "Score after changing the offer."),
                (
                    "Risk change",
                    f"{(alt.Risk-orig.Risk)*100:+.1f} pp",
                    "Difference in percentage points.",
                ),
                (
                    "New monthly bill",
                    f"${alt.MonthlyCharges:,.2f}",
                    "Support is assumed to be included at no additional cost.",
                ),
            ]
        )
        st.caption(
            "This comparison changes model inputs while holding billing history fixed. It cannot establish whether the offer will prevent churn."
        )
        if alt.MonthlyCharges < 18:
            st.warning("The scenario price falls below the training range.")
    a, b = st.columns([1.2, 1])
    with a.container(border=True, key="attribution"):
        st.subheader("What drives the current score?")
        explain(bundle, raw)
    with b.container(border=True, key="actions"):
        st.subheader("Outreach ideas")
        st.caption(
            "Rule-based prompts for the current plan. Validate any intervention with a controlled trial."
        )
        for idea in suggestions(row):
            st.markdown("• " + idea)
        st.divider()
        st.caption("Monthly exposure · current → scenario")
        st.subheader(f"USD {orig.Exposure:,.2f} → {alt.Exposure:,.2f}")
        st.caption(
            "A discount also reduces billed revenue. Lower exposure alone is insufficient evidence of savings."
        )
