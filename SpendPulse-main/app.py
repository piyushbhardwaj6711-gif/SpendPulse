"""SpendPulse dashboard. Start with python -m streamlit run app.py."""

import joblib
import streamlit as st

from spendpulse.analytics import compare_strategies
from spendpulse.dashboard import LEVELS, brand, customer_table, metrics, money_bars, overview
from spendpulse.evaluation import evaluation
from spendpulse.scoring import DATA, FEATURES, MODELS, OPTIONS, optimize, parse_upload, score, split_data
from spendpulse.simulator import simulator

st.set_page_config(page_title="SpendPulse | Customer retention", layout="wide", page_icon="📈")


@st.cache_resource
def load_bundle(version):
    return joblib.load(MODELS / "portfolio.joblib")


@st.cache_data
def demo(version, data_version):
    train, test = split_data()
    sample = score(load_bundle(version)["pipeline"], test)
    sample["Churn"] = sample.customerID.map(test.set_index("customerID").Churn)
    return train, sample


@st.fragment
def planner(df):
    st.header("Retention planner")
    st.caption(
        "Allocate a fixed budget to contacts with the highest positive expected net benefit."
    )
    a, b, c, d = st.columns(4)
    budget = a.number_input("Budget ($)", min_value=0, value=1000, step=100)
    cost = b.number_input("Cost per contact ($)", min_value=0.01, value=10.0, step=1.0)
    capacity = c.number_input("Contact limit", min_value=0, value=150)
    effect = d.slider("Assumed loss prevented", 0, 100, 25, format="%d%%") / 100
    plan = optimize(df, budget, cost, capacity, effect)
    spend = round(len(plan) * cost, 2)
    metrics(
        [
            (
                "Selected customers",
                f"{len(plan):,}",
                "Only contacts with positive expected net benefit.",
            ),
            ("Planned spend", f"${spend:,.2f}", "Contact count × contact cost."),
            (
                "Estimated benefit",
                f"${plan.ExpectedBenefit.sum():,.2f}",
                "Exposure × assumed fraction prevented.",
            ),
            (
                "Estimated net benefit",
                f"${plan.NetBenefit.sum():,.2f}",
                "Estimated benefit less contact costs.",
            ),
        ]
    )
    st.progress(
        min(1.0, spend / budget) if budget else 0.0, text=f"${budget-spend:,.2f} budget remaining"
    )
    if plan.empty:
        st.warning(
            "No contacts fit these limits with positive expected net benefit. Check the budget, contact limit, cost and effectiveness."
        )
        return
    with st.container(border=True, key="compare"):
        a, b = st.columns([1.2, 1])
        options = compare_strategies(df, len(plan), cost, effect)
        with a:
            st.subheader("Net benefit by targeting strategy")
            money_bars(options.iloc[::-1], "strategy", 165)
        with b:
            st.subheader(f"${options.iloc[2]-options.iloc[1]:,.2f} vs. risk alone")
            st.write(
                f"Each strategy contacts {len(plan):,} customers. Random selection uses the portfolio average."
            )
            st.caption(
                "Simulation only. Expected net benefit equals risk × one month of charges × assumed loss prevented "
                "minus contact cost. Costs and effectiveness are uniform. No measured campaign outcomes are available."
            )
    st.subheader("Recommended outreach")
    customer_table(plan, "campaign")


def reset_filters():
    for key in ("contract", "service", "band"):
        st.session_state.pop(key, None)


def main():
    artifact = MODELS / "portfolio.joblib"
    if not artifact.exists():
        st.error("Run python spendpulse/train.py from the application directory to build the model.")
        return
    version = artifact.stat().st_mtime_ns
    bundle = load_bundle(version)
    train, sample = demo(version, DATA.stat().st_mtime_ns)
    header, source = st.columns([3, 1], vertical_alignment="center")
    with header:
        brand()
    with source.popover("Portfolio data", icon=":material/database:", width="stretch"):
        st.caption(
            "Use anonymized data only. Files are processed on the app server. "
            "Remove the file to restore the demo. CSV or TSV, up to 25,000 rows and 12 MB."
        )
        upload = st.file_uploader("Customer file", type=["csv", "tsv"], on_change=reset_filters)
        example = sample[["customerID"] + FEATURES].sample(30, random_state=42)
        st.download_button(
            "Download sample CSV",
            example.to_csv(index=False),
            "sample.csv",
            "text/csv",
            on_click="ignore",
        )
        st.caption(
            "Use the 19 sample predictors. Customer IDs are optional and must be unique. Extra fields are discarded."
        )
    if upload is None:
        portfolio = sample.drop(columns="Churn")
        title = "Telco demo"
    else:
        try:
            portfolio = score(bundle["pipeline"], parse_upload(upload.getvalue()))
        except (ValueError, UnicodeError) as exc:
            st.error(f"Check your upload. {exc} Open Portfolio data to replace or remove it.")
            return
        title = "Uploaded portfolio"
        missing = portfolio.TotalCharges.isna().sum()
        if missing:
            st.info(f"Used the training median to score {missing:,} blank TotalCharges values.")
        if ((portfolio.tenure > 72) | ~portfolio.MonthlyCharges.between(18, 120)).any():
            st.warning(
                "Some profiles fall outside typical training ranges. Interpret their scores cautiously."
            )
    tabs = st.tabs(["Overview", "Retention planner", "Customer simulator", "Model performance"])
    with tabs[0]:
        head, a, b, c, d = st.columns([1.5, 1, 1, 1, 0.3], vertical_alignment="center")
        head.header("Portfolio overview")
        contract = a.selectbox(
            "Contract type",
            ["All contracts"] + OPTIONS["Contract"],
            key="contract",
            label_visibility="collapsed",
        )
        service = b.selectbox(
            "Internet type",
            ["All services"] + OPTIONS["InternetService"],
            format_func=lambda s: "No internet" if s == "No" else s,
            key="service",
            label_visibility="collapsed",
        )
        band = c.selectbox(
            "Risk band", ["All risk levels"] + LEVELS, key="band", label_visibility="collapsed"
        )
        d.button(":material/restart_alt:", help="Reset filters", on_click=reset_filters)
        filtered = portfolio
        for col, choice in [
            ("Contract", contract),
            ("InternetService", service),
            ("Risk_Level", band),
        ]:
            if not choice.startswith("All "):
                filtered = filtered[filtered[col] == choice]
        context = f"{title} · {len(filtered):,} of {len(portfolio):,} customers"
        st.caption(context + " · Filters also apply to the planner and customer simulator.")
        if filtered.empty:
            st.warning("No matching customers. Reset the filters to broaden the selection.")
        else:
            overview(filtered)
    with tabs[1]:
        st.caption(f"{context} · {contract} / {service} / {band}")
        if filtered.empty:
            st.warning("Adjust filters on Overview to include customers.")
        else:
            planner(filtered)
    with tabs[2]:
        simulator(bundle, filtered)
    with tabs[3]:
        evaluation(bundle["metrics"], sample, train, portfolio)


main()
