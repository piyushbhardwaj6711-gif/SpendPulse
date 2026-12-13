"""Presentation helpers for the SpendPulse workspace."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .analytics import segments
from .scoring import export_csv

TEAL, GOLD, CORAL, NAVY = "#078577", "#DB9426", "#DA594E", "#244A70"
LEVELS = ["Low", "Medium", "High"]
COLORS = [TEAL, GOLD, CORAL]


def brand():
    st.html(
        """
    <style>
    [data-testid="stHeader"]{background:transparent;height:1.5rem}
    .block-container{max-width:1380px;padding:1.9rem 4vw 3.5rem}
    [data-testid="stMetric"],.st-key-distribution,.st-key-segment,.st-key-attribution,
    .st-key-curves,.st-key-reliability,.st-key-compare,.st-key-case,.st-key-actions{
        background:white;border-radius:15px}
    [data-testid="stMetric"]{padding:14px 18px;border:1px solid #dce4ed}
    [data-testid="stMetricValue"]{font-size:clamp(22px,2.15vw,32px);font-weight:670;letter-spacing:-1px}
    [data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"],.stCaption p,
    [data-testid="stMarkdownContainer"] small, small{color:#49617a!important}
    [data-testid="stMetricLabel"]{color:#455c75}
    [role="tablist"]{gap:1.5rem}
    [role="tab"] p{font-weight:600;font-size:15px}
    h2,h3{letter-spacing:-.035em;padding:0!important}
    h2{font-size:1.65rem!important} h3{font-size:1.13rem!important}
    .mast{display:flex;align-items:center;gap:12px;font-size:26px;font-weight:760;letter-spacing:-1px}
    .mast span{color:#087c70}
    .pulse{display:grid;place-items:center;width:42px;height:42px;border-radius:13px;background:#112B43}
    .pulse:after{content:"";width:30px;height:26px;background:#57E3BC;
      clip-path:polygon(0 48%,22% 48%,37% 3%,59% 75%,72% 30%,81% 48%,100% 48%,100% 60%,75% 60%,74% 57%,59% 100%,37% 32%,28% 60%,0 60%)}
    .mast small{letter-spacing:.02em;font-size:14px;font-weight:500;
                border-left:1px solid #ccd6e0;padding-left:16px;margin-left:6px}
    .insight{background:#e1f3f0;color:#0d504b;font-size:14px;padding:12px 16px;border-radius:10px}
    @media(max-width:700px){.mast small{display:none}.block-container{padding:2rem 1rem}
      [role="tablist"]{gap:.8rem}[role="tab"] p{font-size:14px}}
    </style>
    """
    )
    st.html(
        """
    <div class="mast"><div class="pulse"></div><div>Spend<span>Pulse</span></div><small>Customer retention</small></div>
    """
    )


def metrics(items):
    for column, (label, value, hint) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=hint)


def chart(fig, height=225, key=None):
    fig.update_layout(
        height=height,
        margin=dict(t=10, b=10, l=6, r=15),
        font=dict(family="Arial", color="#465C72", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hoverlabel=dict(bgcolor="white"),
        xaxis=dict(showgrid=False, zeroline=False, automargin=True, fixedrange=True),
        yaxis=dict(gridcolor="#E9EFF5", zeroline=False, automargin=True, fixedrange=True),
    )
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False, "scrollZoom": False})


def money_bars(series, key, height=205):
    labels = [str(k).replace(" (automatic)", "") for k in series.index]
    fig = go.Figure(
        go.Bar(
            x=series.values,
            y=labels,
            orientation="h",
            width=0.55,
            marker_color=[CORAL if v < 0 else TEAL if v == series.max() else NAVY for v in series],
            texttemplate="$%{x:,.0f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>$%{x:,.2f}<extra></extra>",
        )
    )
    pad = max(1, series.abs().max() * 0.38)
    fig.update_yaxes(autorange="reversed", ticks="outside", tickcolor="rgba(0,0,0,0)")
    fig.update_xaxes(
        visible=False,
        range=[min(0, series.min() - pad) if series.min() < 0 else 0, max(0, series.max()) + pad],
    )
    chart(fig, height, key)


def overview(df):
    metrics(
        [
            ("Customers", f"{len(df):,}", "Unique customers in the selection."),
            ("Average churn risk", f"{df.Risk.mean():.1%}", "Mean predicted probability."),
            ("Monthly charges", f"${df.MonthlyCharges.sum():,.0f}", "Sum of monthly charges."),
            (
                "Revenue at risk",
                f"${df.Exposure.sum():,.0f}",
                "Churn probability × one month of charges, summed across customers.",
            ),
        ]
    )
    left, right = st.columns([1.08, 1])
    with left.container(border=True, key="distribution"):
        st.subheader("Churn risk distribution")
        st.caption("Customers per 5 percentage points of predicted risk")
        edges = np.arange(21) / 20
        counts = np.histogram(df.Risk, bins=edges)[0]
        fig = go.Figure(
            go.Bar(
                x=edges[:-1] + 0.025,
                y=counts,
                marker_color=[TEAL] * 7 + [GOLD] * 6 + [CORAL] * 7,
                customdata=[f"{i}–{i+5}%" for i in range(0, 100, 5)],
                hovertemplate="%{customdata} risk<br>%{y:,} customers<extra></extra>",
            )
        )
        fig.update_xaxes(tickformat=".0%", dtick=0.2, range=[0, 1.01])
        fig.update_yaxes(rangemode="tozero", tickformat=",d")
        if max(counts) < 6:
            fig.update_yaxes(dtick=1)
        chart(fig, 210, "histogram")
        shares = df.Risk_Level.value_counts()
        st.html(
            '<div style="display:flex;justify-content:space-around;font-size:14px">'
            + "".join(
                f'<div><span style="color:{color}">●</span> {level} <b>{shares.get(level,0):,}</b></div>'
                for level, color in zip(LEVELS, COLORS)
            )
            + "</div>"
        )
    with right.container(border=True, key="segment"):
        a, b = st.columns([1.2, 1], vertical_alignment="center")
        a.subheader("Revenue at risk")
        dimension = b.selectbox(
            "Group revenue by",
            ["Contract", "InternetService", "PaymentMethod", "Tenure"],
            format_func=lambda x: {"InternetService": "Internet", "PaymentMethod": "Payment"}.get(
                x, x
            ),
            label_visibility="collapsed",
        )
        groups = segments(df, dimension)
        money_bars(groups.set_index("segment").exposure, "groups", 219)
        top = groups.iloc[0]
        if groups.exposure.sum():
            st.caption(
                f"{top.segment} accounts for {top.exposure/groups.exposure.sum():.1%} of exposure."
            )
        else:
            st.caption("No monthly charges in this selection.")
    with st.expander("Compare segments and risk bands"):
        st.caption(
            "Low risk <35% · Medium 35% to <65% · High ≥65%. These are display bands. The planner uses continuous risk."
        )
        st.dataframe(
            groups.rename(
                columns={
                    "segment": "Segment",
                    "customers": "Customers",
                    "risk": "Mean risk",
                    "charges": "Monthly charges",
                    "exposure": "Revenue at risk",
                }
            ).style.format(
                {
                    "Mean risk": "{:.1%}",
                    "Monthly charges": "${:,.2f}",
                    "Revenue at risk": "${:,.2f}",
                }
            ),
            hide_index=True,
        )
    st.subheader("Customer priorities")
    st.caption(
        "Ranked by predicted risk × monthly charges. Explore a customer in the simulator or fund outreach in the planner."
    )
    customer_table(df, "portfolio")


def customer_table(df, filename):
    labels = {
        "customerID": "Customer ID",
        "Contract": "Contract",
        "tenure": "Months",
        "MonthlyCharges": "Monthly charges",
        "Risk": "Churn risk",
        "Risk_Level": "Risk level",
        "Exposure": "Revenue at risk",
        "ExpectedBenefit": "Expected benefit",
        "NetBenefit": "Net benefit",
    }
    view = df[[k for k in labels if k in df]].rename(columns=labels)
    view["Churn risk"] = view["Churn risk"] * 100
    config = {
        label: st.column_config.NumberColumn(format="$%.2f")
        for label in ["Monthly charges", "Revenue at risk", "Expected benefit", "Net benefit"]
    }
    config["Churn risk"] = st.column_config.ProgressColumn(
        format="%.1f%%", min_value=0, max_value=100
    )
    st.dataframe(
        view,
        hide_index=True,
        column_config=config,
        height=min(392, 42 + 35 * len(view)),
        key=filename + "_grid",
    )
    st.download_button(
        "Download ranked CSV",
        export_csv(df),
        filename + ".csv",
        "text/csv",
        key=filename,
        icon=":material/download:",
        on_click="ignore",
    )
