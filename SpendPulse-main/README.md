# SpendPulse | Customer retention analytics

Which customers should a retention team contact with a limited budget? SpendPulse scores telecom customers, ranks their exposure and builds a contact list under a fixed budget. Users can inspect an individual prediction with SHAP.

![SpendPulse portfolio overview](assets/overview.png)

## Try it locally

Tested with Python 3.14 on Windows. From the project root, create and activate a virtual environment and install the dependencies. The repository includes the dataset and fitted pipeline.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS or Linux use `source .venv/bin/activate` to activate the environment. To reproduce the model and run the tests, use the following commands.

```bash
python src/train.py
python -m unittest discover -s tests -v
```

## Explore the demo

1. **Overview** opens on the 1,409 test customers. Filter by contract, internet service and risk level. Month-to-month customers account for about 87% of the sample's estimated revenue exposure. Download the ranked table to inspect individual rows.
2. **Retention planner** uses the same filters. Change budget, contact cost, contact limit or assumed effectiveness. Download the recommended outreach list.
3. **Single prediction** scores a separate profile. Change the contract and toggle SHAP to see which features contribute to the model's estimate. These associations do not establish causal effects.
4. **Portfolio data** provides a sample CSV and accepts comma- or tab-separated files with the 19 predictor columns. Provide a unique customerID or omit it to use row numbers. Blank TotalCharges values use the training median. Extra columns, including Churn, are excluded from prediction and retained in exports. Churn_Probability is a percentage.

![Retention planner](assets/planner.png)

## How the campaign works

- **Revenue at risk** equals predicted churn probability multiplied by one month of charges.
- **Expected net benefit** equals revenue at risk multiplied by the assumed fraction of loss prevented, less the contact cost.
- The planner ranks positive net benefits and selects up to the smaller of the contact limit and the number of contacts the budget can fund. This maximizes the projected net benefit under equal contact costs, constant effectiveness and additive benefits. It can leave budget unspent.

The demo assumes a $1,000 budget, $10 per contact, capacity for 150 contacts and 25% loss prevention. These are adjustable scenario inputs. The data contains no experimental campaign outcomes. One month of charges is a proxy for potential loss. Validate the time horizon, calibration and intervention effects before using these estimates operationally.

## Model evaluation

The [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) contains 7,043 records. An 80/20 stratified split with seed 42 reproduces the project's original test cohort. Previously inspected during development, this cohort is a retrospective benchmark. A fresh, later cohort would provide a stronger check of generalization.

Each training fold fits its own median imputation, numeric scaling and categorical encoding. Five-fold stratified cross-validation on the training partition selected logistic regression by mean Brier score (0.1351 versus 0.1362 for random forest, lower is better). Both models use the observed class distribution. Training saves the winning pipeline, SHAP background and metrics in `models/portfolio.joblib`.

| Test metric | Result |
|---|---:|
| ROC-AUC | 0.8418 |
| Brier score | 0.1381 |
| Average predicted risk | 26.79% |
| Observed churn | 26.54% |
| Precision at 50% | 65.72% |
| Recall at 50% | 55.88% |
| Actual churners among 100 highest risk scores | 73 |
| Lift at 100 versus random targeting | 2.75× |

The top 100 by **risk** differ from the planner's top contacts by **expected net benefit**. The model misses about 44% of churners at a 50% threshold. The dashboard's 35% and 65% risk boundaries are descriptive bands. The optimizer uses continuous probabilities. Similar aggregate predicted and observed rates alone do not establish calibration for every segment.

[Full evaluation](models/metrics.json) · [Training](src/train.py) · [Scoring and optimization](src/scoring.py) · [Dashboard](src/dashboard.py) · [Tests](tests/test_portfolio.py)
