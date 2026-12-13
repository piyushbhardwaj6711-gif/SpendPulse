# SpendPulse · Customer churn and retention planning

**[Open the live dashboard](https://spendpulse.streamlit.app/) · [Inspect the model results](SpendPulse-main/models/metrics.json) · [Run locally](SpendPulse-main/README.md) · [Tests](SpendPulse-main/tests)**

If a team can contact only 100 customers, who should it call? SpendPulse ranks customers by churn probability, estimates the monthly revenue exposed to churn, and compares outreach strategies under a fixed budget.

![Of the 100 highest-risk customers, 73 churned. Random targeting would find about 27 on average.](SpendPulse-main/assets/benchmark.svg)

## Try the demo

1. In **Overview**, group revenue at risk by tenure or contract. Month-to-month customers account for 87% of exposure in the demo.
2. In **Retention planner**, compare strategies with 100 contacts each. At $10 per contact and an assumed 25% of losses prevented, ranking by exposure projects **$97.97 more net benefit** than ranking by risk alone. Change the assumptions to see when outreach stops paying off.
3. In **Customer simulator**, select a customer and switch the proposed contract to two years. Inspect the current prediction's SHAP waterfall and compare the scenario score.
4. In **Model performance**, move the threshold from 32% to 50%. See which errors become less frequent and inspect subgroup results.

Only the historical churn labels are observed. The campaign benefits are simulations, and the offer comparison cannot establish intervention effects.

## Model results

The [Telco dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) contains 7,043 customers. Five-fold cross-validation on 5,634 training rows compared five candidates. Gradient boosting achieved the lowest Brier score. Logistic regression fell within one standard error and provides straightforward feature contributions.

| Test measure | Result |
|---|---:|
| ROC-AUC, 95% bootstrap interval | 0.842 (0.819–0.864) |
| Average precision | 0.634 |
| Brier score | 0.138 |
| Predicted vs. observed churn | 26.79% vs. 26.54% |
| Precision / recall at 32% | 53.2% / 72.7% |
| Precision / recall at 50% | 65.7% / 55.9% |

The 32% threshold maximizes F1 on out-of-fold training predictions. The 1,409-row test cohort was inspected in earlier iterations. A new time-based cohort is needed to evaluate future generalization.

## Engineering

- [Training](SpendPulse-main/spendpulse/train.py) fits preprocessing inside each fold and saves the selected pipeline, explanation reference sample, dataset fingerprint and metrics.
- [Scoring](SpendPulse-main/spendpulse/scoring.py) shares input validation, prediction and campaign optimization across the Streamlit app and optional [FastAPI service](SpendPulse-main/spendpulse/api.py).
- [Analytics](SpendPulse-main/spendpulse/analytics.py) uses SQLite for customer segments and computes risk contributions, strategy comparisons and distribution shifts.
- [Automated checks](.github/workflows/tests.yml) exercise the model, dashboard, API and Docker image.

## Quick start

From a checkout with Python 3.13 and a virtual environment active, run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The repository entry point delegates to [the application directory](SpendPulse-main/). The public demo includes a sample file. Use anonymized examples only.
