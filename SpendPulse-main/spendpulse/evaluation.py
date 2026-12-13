import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .analytics import threshold_stats, distribution_shift
from .dashboard import TEAL, NAVY, metrics, chart


def curve(x, y, name, baseline, points=False):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=baseline, line=dict(color="#92A2B5", dash="dot"), hoverinfo="skip")
    fig.add_scatter(
        x=x,
        y=y,
        mode="lines+markers" if points else "lines",
        line=dict(color=TEAL, width=3),
        hovertemplate="%{x:.1%} · %{y:.1%}<extra></extra>",
    )
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.03])
    chart(fig, 210, name)


@st.fragment
def evaluation(m, benchmark, train, portfolio):
    st.header("Model performance")
    st.caption(
        f"{m['selected']} · {m['train_rows']:,} training rows · {len(benchmark):,} test rows · "
        "Fixed Telco benchmark, independent of uploads and filters"
    )
    y = benchmark.Churn.eq("Yes").astype(int).to_numpy()
    p = benchmark.Risk.to_numpy()
    lo, hi = m["auc_interval"]
    metrics(
        [
            (
                "ROC-AUC",
                f"{m['roc_auc']:.3f}",
                f"95% bootstrap interval {lo:.3f}–{hi:.3f} across 500 resamples.",
            ),
            (
                "Average precision",
                f"{m['average_precision']:.3f}",
                f"Churn prevalence {y.mean():.1%}.",
            ),
            (
                "Brier score",
                f"{m['brier']:.3f}",
                "Mean squared probability error. Lower is better.",
            ),
            (
                "Top 100 lift",
                f"{m['lift_at_100']:.2f}×",
                "Precision at 100 divided by the observed churn rate.",
            ),
        ]
    )
    st.html(
        f'<div class="insight"><b>{m["top_100_churners"]} of the 100 highest-risk customers churned.</b> '
        f"Random targeting would find about {100*y.mean():.0f} on average. The planner also considers monthly charges.</div>"
    )
    with st.container(border=True):
        a, b = st.columns([1, 1])
        a.subheader("Decision threshold")
        cutoff = (
            a.slider(
                "Flag customers at or above", 1, 99, round(100 * m["threshold"]), format="%d%%"
            )
            / 100
        )
        a.caption(
            f"Default {m['threshold']:.0%} maximizes F1 across out-of-fold training predictions. "
            "Moving this slider explores test results only. The planner uses continuous scores."
        )
        stats = threshold_stats(y, p, cutoff)
        b.subheader("Confusion matrix")
        b.table(
            pd.DataFrame(
                {"Flagged": [stats["tp"], stats["fp"]], "Unflagged": [stats["fn"], stats["tn"]]},
                index=["Churned", "Stayed"],
            )
        )
        st.write(
            f"**{stats['tp']+stats['fp']:,} flagged** · Precision **{stats['precision']:.1%}** · "
            f"Recall **{stats['recall']:.1%}** · F1 **{stats['f1']:.3f}** · {stats['fn']} missed churners"
        )
    a, b = st.columns(2)
    with a.container(border=True, key="curves"):
        graph = st.selectbox(
            "Ranking chart",
            ["Cumulative gains", "Precision vs. recall", "ROC curve"],
            label_visibility="collapsed",
        )
        if graph == "Cumulative gains":
            st.caption("Share contacted vs. churners found, ranked by risk")
            ranked = y[np.argsort(-p, kind="stable")]
            curve(
                np.arange(len(y) + 1) / len(y), np.r_[0, ranked.cumsum() / y.sum()], "gains", [0, 1]
            )
        elif graph == "Precision vs. recall":
            precision, recall, _ = precision_recall_curve(y, p)
            st.caption("Recall vs. precision · dashed line shows prevalence")
            curve(recall, precision, "pr", [y.mean()] * 2)
        else:
            fpr, tpr, _ = roc_curve(y, p)
            st.caption("False positive rate vs. true positive rate")
            curve(fpr, tpr, "roc", [0, 1])
    with b.container(border=True, key="reliability"):
        st.subheader("Probability calibration")
        st.caption(f"Predicted {p.mean():.1%} vs. observed {y.mean():.1%} · ten equal-count groups")
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        curve(predicted, observed, "calibration", [0, 1], True)
    with st.expander("Model selection and limitations"):
        cv = pd.DataFrame(m["cv"]).T
        st.dataframe(cv.style.format("{:.4f}"))
        st.write(
            f"Best mean Brier score: **{cv.Brier.idxmin()}**. We chose **{m['selected']}** "
            "using a simplicity preference within one standard error of the lowest five-fold Brier score. "
            "SE describes variability across folds. AP is average precision."
        )
        st.caption(
            f"95% ROC-AUC interval {lo:.3f}–{hi:.3f} from 500 bootstrap resamples of test predictions. "
            "This retrospective split was inspected in earlier development. Validate on a new cohort before operational use."
        )
        st.download_button(
            "Download metrics",
            json.dumps(m, indent=2),
            "metrics.json",
            "application/json",
            on_click="ignore",
        )
    with st.expander("Error analysis by customer segment"):
        field = st.selectbox(
            "Compare errors by", ["Contract", "InternetService", "gender", "SeniorCitizen"]
        )
        table = []
        for segment, group in benchmark.groupby(field):
            truth = group.Churn.eq("Yes").astype(int)
            result = threshold_stats(truth, group.Risk, cutoff)
            table.append(
                {
                    "Segment": str(segment),
                    "Rows": len(group),
                    "Churners": int(truth.sum()),
                    "Missed": result["fn"],
                    "False alarms": result["fp"],
                    "Recall": f"{result['recall']:.1%}" if truth.sum() else "—",
                }
            )
        st.dataframe(pd.DataFrame(table), hide_index=True)
        st.caption(
            "Uses the threshold above. Small subgroup counts can make rates unstable. Differences warrant review."
        )
    with st.expander("Data drift check · current portfolio vs. training"):
        shift = distribution_shift(train, portfolio)
        st.caption(
            f"Compares all {len(portfolio):,} rows before filters. Total variation ranges from 0 (same mix) "
            "to 1 (no overlap). Different mixes can arise from small samples or targeted lists. This does not measure accuracy."
        )
        st.dataframe(
            shift.rename("Distance").rename_axis("Feature").reset_index(),
            column_config={
                "Distance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")
            },
            hide_index=True,
        )
