"""Portfolio charts and reusable interface components."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TEAL, GOLD, CORAL = "#0C9486", "#E4A237", "#E36257"
INK = "#142842"
LEVELS = ["Low", "Medium", "High"]
COLORS = [TEAL, GOLD, CORAL]


def brand():
    st.html("""
    <style>
    [data-testid="stHeader"]{background:transparent;height:2rem}
    .block-container{max-width:1330px;padding:2rem 3.5vw 3rem}
    .st-key-distribution,.st-key-contracts,[data-testid="stMetric"]{
       background:white;border-radius:15px}
    [data-testid="stMetric"]{padding:16px 20px;border:1px solid #dfe6ef}
    [data-testid="stMetricValue"]{font-size:1.85rem;font-weight:650;letter-spacing:-1px}
    [data-testid="stMetricLabel"],[data-testid="stCaptionContainer"] p{color:#546981!important}
    [data-baseweb="tab-list"]{gap:2rem}
    [data-baseweb="tab"] p{font-weight:600;font-size:15px}
    h2,h3{letter-spacing:-.035em;padding:0!important}
    h2{font-size:1.65rem!important} h3{font-size:1.12rem!important}
    .mast{display:flex;align-items:center;gap:12px;font-size:25px;font-weight:750;letter-spacing:-1px}
    .mast span{color:#098779}
    .pulse{display:grid;place-items:center;width:40px;height:40px;border-radius:12px;background:#112B43}
    .pulse:after{content:"";width:30px;height:26px;background:#57E3BC;
      clip-path:polygon(0 48%,22% 48%,37% 3%,59% 75%,72% 30%,81% 48%,100% 48%,100% 60%,75% 60%,74% 57%,59% 100%,37% 32%,28% 60%,0 60%)}
    .mast small{letter-spacing:.02em;font-size:13px;color:#60728a;font-weight:500;
                border-left:1px solid #ccd6e0;padding-left:16px;margin-left:6px}
    @media(max-width:700px){.mast small{display:none}.block-container{padding:2rem 1rem}}
    </style>
    """)
    st.html("""
    <div class="mast"><div class="pulse"></div><div>Spend<span>Pulse</span></div><small>Customer retention</small></div>
    """)


def metrics(items):
    for column, (label, value, hint) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=hint)


def chart(fig, height=225):
    fig.update_layout(height=height, margin=dict(t=8, b=8, l=0, r=8),
                      font=dict(family="Arial", color="#52647B", size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, hoverlabel=dict(bgcolor="white"),
                      xaxis=dict(showgrid=False, zeroline=False, automargin=True),
                      yaxis=dict(gridcolor="#E9EFF5", zeroline=False, automargin=True))
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def overview(df):
    metrics([
        ("Customers", f"{len(df):,}", "Unique customers in the current selection."),
        ("Average churn risk", f"{df.Risk.mean():.1%}", "Mean predicted probability, not observed churn."),
        ("Monthly revenue", f"${df.MonthlyCharges.sum():,.0f}", "Sum of monthly charges."),
        ("Revenue at risk", f"${df.Exposure.sum():,.0f}", "Sum of churn risk × one month of charges."),
    ])
    left, right = st.columns([1.12, 1])
    with left.container(border=True, key="distribution"):
        st.subheader("Churn risk distribution")
        st.caption("Customers by predicted risk · 5 percentage points per bar")
        edges = np.linspace(0, 1, 21)
        counts = np.histogram(df.Risk, bins=edges)[0]
        colors = [TEAL]*7 + [GOLD]*6 + [CORAL]*7
        fig = go.Figure(go.Bar(x=edges[:-1]+.025, y=counts, marker_color=colors,
                               customdata=[f"{i}–{i+5}%" for i in range(0, 100, 5)],
                               hovertemplate="%{customdata} risk<br>%{y:,} customers<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", dtick=.2, range=[0, 1])
        fig.update_yaxes(rangemode="tozero")
        chart(fig, 195)
        shares = df.Risk_Level.value_counts()
        st.html('<div style="display:flex;justify-content:space-around;font-size:14px">' +
                ''.join(f'<div><span style="color:{color}">●</span> {level} <b>{shares.get(level,0):,}</b></div>'
                        for level, color in zip(LEVELS, COLORS)) + '</div>')
    with right.container(border=True, key="contracts"):
        st.subheader("Revenue at risk by contract")
        st.caption("One month of charges weighted by churn risk")
        groups = df.groupby("Contract").Exposure.sum().sort_values()
        fig = go.Figure(go.Bar(x=groups.values, y=groups.index, orientation="h",
                               marker_color="#234B72", texttemplate="$%{x:,.0f}", textposition="outside",
                               textfont=dict(color=INK, size=14), width=.46,
                               hovertemplate="%{y}<br>$%{x:,.2f} at risk<extra></extra>"))
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(visible=False, range=[0, max(1, groups.max()*1.38)])
        chart(fig, 195)
        if groups.sum() > 0:
            st.caption(f"{groups.idxmax()} accounts for {groups.max()/groups.sum():.1%} of exposure.")
        else:
            st.caption("No revenue exposure in this selection.")
    st.subheader("Customer priorities")
    st.caption("Ranked by revenue at risk. Open the retention planner to apply a budget.")
    customer_table(df, "portfolio")


def customer_table(df, filename):
    labels = {"customerID": "Customer ID", "Contract": "Contract", "tenure": "Months",
              "MonthlyCharges": "Monthly charges", "Risk": "Churn risk", "Risk_Level": "Risk level",
              "Exposure": "Revenue at risk", "ExpectedBenefit": "Expected benefit", "NetBenefit": "Net benefit"}
    view = df[[k for k in labels if k in df]].rename(columns=labels)
    view["Churn risk"] = view["Churn risk"] * 100
    config = {label: st.column_config.NumberColumn(format="$%.2f") for label in
              ["Monthly charges", "Revenue at risk", "Expected benefit", "Net benefit"]}
    config["Churn risk"] = st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
    st.dataframe(view, hide_index=True, column_config=config, height=min(392, 40+35*len(view)))
    export = df.rename(columns={"Risk": "Churn_Probability", "Exposure": "Revenue_at_risk"}).copy()
    export["Churn_Probability"] = (df.Risk * 100).round(3)
    st.download_button("Download ranked CSV", export.to_csv(index=False, float_format="%.4f"),
                       filename+".csv", "text/csv", key=filename, icon=":material/download:")
