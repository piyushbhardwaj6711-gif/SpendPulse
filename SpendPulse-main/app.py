"""SpendPulse • streamlit run app.py"""
import io

import joblib
import pandas as pd
import streamlit as st

from src.dashboard import LEVELS, brand, customer_table, metrics, overview
from src.scoring import (ADDONS, DATA, FEATURES, MODELS, OPTIONS, optimize,
                         score, split_data, validate)

st.set_page_config(page_title="SpendPulse | Customer retention", layout="wide", page_icon="📈")


@st.cache_resource
def load_bundle(version):
    return joblib.load(MODELS / "portfolio.joblib")


@st.cache_data
def demo(version, data_version):
    _, test = split_data()
    return score(bundle["pipeline"], test)


def planner(df):
    st.subheader("Plan a retention campaign")
    st.caption("Estimate one month of retained revenue. Adjust the assumptions to see which contacts are worth funding.")
    a, b, c, d = st.columns(4)
    budget = a.number_input("Budget ($)", min_value=0, value=1000, step=100)
    cost = b.number_input("Cost per contact ($)", min_value=1, value=10)
    capacity = c.number_input("Contact limit", min_value=0, value=150)
    effect = d.slider("Assumed loss prevented", 0, 100, 25, format="%d%%") / 100
    plan = optimize(df, budget, cost, capacity, effect)
    spend = len(plan)*cost
    metrics([
        ("Selected customers", f"{len(plan):,}", "Only contacts with positive expected net benefit."),
        ("Planned spend", f"${spend:,}", f"${budget-spend:,} remaining."),
        ("Estimated benefit", f"${plan.ExpectedBenefit.sum():,.2f}", "Exposure × assumed fraction prevented."),
        ("Estimated net benefit", f"${plan.NetBenefit.sum():,.2f}", "Estimated benefit less contact costs."),
    ])
    st.progress(spend/budget if budget else 0, text=f"${budget-spend:,} budget remaining")
    st.info("This simulation assumes the same cost and effectiveness for each contact. "
            "Expected net benefit = churn risk × monthly charge × assumed loss prevented − contact cost. "
            "The dataset does not measure campaign effects.")
    if plan.empty:
        st.warning("No contacts fit the budget and limit with a positive expected net benefit.")
        return
    st.subheader("Recommended outreach")
    customer_table(plan, "campaign")


def explain(raw):
    import matplotlib.pyplot as plt
    import shap
    pipeline = bundle["pipeline"]
    prep, model = pipeline[0], pipeline[1]
    x = prep.transform(validate(raw))
    names = prep.get_feature_names_out()
    if hasattr(model, "coef_"):
        sv = shap.LinearExplainer(model, bundle["background"], feature_names=names)(x)[0]
        st.caption("Contributions are in log-odds. Numeric features are standardized.")
    else:
        sv = shap.TreeExplainer(model, feature_names=names)(x)[0, :, 1]
        st.caption("Contributions are in probability units. Numeric features are standardized.")
    shap.plots.waterfall(sv, max_display=10, show=False)
    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)


def profile():
    st.subheader("Score one customer")
    st.caption("This profile is independent of the portfolio filters. Changes update the estimate automatically.")
    entry, result = st.columns([1.25, 1])
    with entry.container(border=True):
        row = {}
        a, b = st.columns(2)
        row["tenure"] = a.number_input("Tenure (months)", 0, value=12)
        row["MonthlyCharges"] = b.number_input("Monthly charges ($)", 0., value=70.)
        row["TotalCharges"] = a.number_input("Total charges ($)", 0., value=None,
                                             placeholder="Use training median")
        row["Contract"] = b.selectbox("Contract", OPTIONS["Contract"])
        row["PaymentMethod"] = a.selectbox("Payment method", OPTIONS["PaymentMethod"])
        row["PaperlessBilling"] = b.selectbox("Paperless billing", OPTIONS["PaperlessBilling"])
        row["InternetService"] = a.selectbox("Internet service", OPTIONS["InternetService"])
        row["PhoneService"] = b.selectbox("Phone service", OPTIONS["PhoneService"], index=1)
        with st.expander("Services and demographics"):
            for col, label in zip(ADDONS, ["Online security", "Online backup", "Device protection",
                                           "Tech support", "Streaming TV", "Streaming movies"]):
                row[col] = ("No internet service" if row["InternetService"] == "No"
                            else st.selectbox(label, OPTIONS[col][:2]))
            row["MultipleLines"] = ("No phone service" if row["PhoneService"] == "No"
                                    else st.selectbox("Multiple lines", OPTIONS["MultipleLines"][:2]))
            row["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
            for col in ["gender", "Partner", "Dependents"]:
                row[col] = st.selectbox(col.title(), OPTIONS[col])
    raw = pd.DataFrame([row])
    with result:
        p = score(bundle["pipeline"], raw).iloc[0]
        st.metric("Predicted churn risk", f"{p.Risk:.1%}")
        st.progress(p.Risk, text=f"{p.Risk_Level} risk · ${p.Exposure:,.2f} monthly revenue at risk")
        if st.toggle("Show SHAP explanation"):
            explain(raw)
        with st.expander("View input"):
            st.dataframe(raw.astype(str).T)


artifact = MODELS / "portfolio.joblib"
if not artifact.exists():
    st.error("Run python src/train.py to generate the model, then refresh.")
    st.stop()
version = artifact.stat().st_mtime_ns
bundle = load_bundle(version)
header, source = st.columns([3, 1], vertical_alignment="center")
with header:
    brand()
with source.popover("Portfolio data", icon=":material/database:", width="stretch"):
    st.caption("Upload a comma- or tab-separated file. Use one row per customer. "
               "Remove the file to restore the demo.")
    upload = st.file_uploader("Customer file", type=["csv", "tsv"])
    sample = demo(version, DATA.stat().st_mtime_ns)
    example = sample[["customerID"] + FEATURES].sample(30, random_state=42)
    st.download_button("Download sample CSV", example.to_csv(index=False),
                       "sample.csv", "text/csv")
if upload is None:
    portfolio = sample
    title = "Telco demo · Test sample"
else:
    try:
        contents = upload.getvalue()
        separator = "\t" if b"\t" in contents.partition(b"\n")[0] else ","
        frame = pd.read_csv(io.BytesIO(contents), sep=separator,
                            dtype={"customerID": "string"})
        portfolio = score(bundle["pipeline"], frame)
    except (ValueError, UnicodeError, pd.errors.ParserError) as e:
        st.error(f"Check your upload. {e}")
        st.stop()
    title = "Uploaded portfolio"

dashboard, campaign, individual = st.tabs(["Overview", "Retention planner", "Single prediction"])
# Controls are shared across the overview and planner via the same filtered frame.
with dashboard:
    heading, first, second, third = st.columns([1.65, 1, 1, 1], vertical_alignment="bottom")
    heading.header("Portfolio overview")
    contract = first.selectbox("Contract type", ["All contracts"] + OPTIONS["Contract"],
                               label_visibility="collapsed")
    service = second.selectbox("Internet type", ["All services"] + OPTIONS["InternetService"],
                               format_func=lambda s: "No internet" if s == "No" else s,
                               label_visibility="collapsed")
    level = third.selectbox("Risk band", ["All risk levels"] + LEVELS, label_visibility="collapsed")
    filtered = portfolio
    for name, selection, default in [("Contract", contract, "All contracts"),
                                     ("InternetService", service, "All services"),
                                     ("Risk_Level", level, "All risk levels")]:
        if selection != default:
            filtered = filtered[filtered[name] == selection]
    st.caption(f"{title} · {len(filtered):,} of {len(portfolio):,} customers · "
               "Low risk below 35%, medium 35% to under 65%, high 65% and above")
    if filtered.empty:
        st.warning("No matching customers. Try a broader selection.")
    else:
        overview(filtered)
    with st.expander("Model and assumptions"):
        m = bundle["metrics"]
        st.write(f"{m['selected']} · Test ROC-AUC {m['roc_auc']:.3f} · "
                 f"Brier score {m['brier']:.3f} · Top 100 lift {m['lift_at_100']:.2f}×")
        st.caption("Metrics use the fixed Telco test split. Risk bands are display conventions. "
                   "Revenue at risk uses one month of charges as a proxy for potential loss, "
                   "not a validated forecast of future revenue.")
with campaign:
    st.caption(f"{title} · {len(filtered):,} customers · {contract} / {service} / {level} · "
               "Change filters in Overview.")
    if filtered.empty:
        st.warning("Change the Overview filters to include customers.")
    else:
        planner(filtered)
with individual:
    profile()
