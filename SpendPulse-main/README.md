# SpendPulse developer guide

[Live app](https://spendpulse.streamlit.app/) · [Project overview](../README.md) · [Evaluation report](models/metrics.json)

Run the following commands from this directory inside a Python 3.13 or 3.14 virtual environment.

```sh
python -m pip install -r requirements-api.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

For the dashboard alone install `requirements.txt`. The optional API tests skip when its dependencies are absent. The model and data are included. To refit, run `python spendpulse/train.py` and restart the app. Training overwrites the bundle and JSON metrics. Only load trusted Joblib files.

## Input and output

Use **Portfolio data → Download sample CSV** to see the input columns. The UI reads UTF-8 CSV or TSV, up to 12 MiB and 25,000 rows. Include all 19 fields in [FEATURES](spendpulse/scoring.py). Give each row a unique customerID or omit the column to generate IDs. Keep blank TotalCharges empty for training-median imputation. SeniorCitizen must be 0 or 1. Customers without internet need 'No internet service' in all six add-on columns. MultipleLines must agree with PhoneService.

Uploads are processed server-side. Use anonymized identifiers. The application drops extra fields before scoring and exporting. CSV Churn_Probability is a percentage. The JSON API returns Risk in [0,1]. Both rank by monthly exposure. Risk labels use 35% and 65% boundaries only for display.

## How scores and plans work

- The stratified split uses seed 42. Imputation, scaling and one-hot encoding are fitted on training rows within each fold. The calibrated candidate uses an additional three inner folds.
- The selection rule takes the first candidate within one standard error of the best mean Brier score, in order of preference for simple explanations. Threshold tuning searches 1% to 99% in one-point steps on out-of-fold predictions. The 500-resample bootstrap describes test sampling variability for the fitted model.
- For the logistic model, interventional SHAP values are coefficients multiplied by deviations from the reference mean in transformed space. The app sums dummy contributions by original feature. The test suite reconstructs each checked prediction from the reference plus contributions.
- Exposure = monthly charge × churn probability. Expected net benefit = exposure × assumed fraction of losses prevented − contact cost. With uniform costs and additive benefits, take the highest positive benefits up to the smaller of the contact cap and affordable count. Ties retain input order. The random baseline uses the population mean at the same contact count.
- The drift panel compares empirical training and portfolio distributions with total variation distance. An unusual customer mix is a reason to investigate. It cannot measure future prediction errors without labels.

## Optional JSON service

```sh
python -m uvicorn spendpulse.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs). This local service has no authentication. The public Streamlit deployment runs the dashboard only.

```python
import httpx
from spendpulse.scoring import split_data

rows = split_data()[1].head(10).drop(columns="Churn").to_dict("records")
with httpx.Client(base_url="http://127.0.0.1:8000") as client:
    print(client.get("/health").raise_for_status().json())
    print(client.post("/predict", json={"customers": rows}).raise_for_status().json())
    result = client.post("/campaign", json=dict(
        customers=rows, budget=50, cost=5, capacity=10, effectiveness=0.25
    ))
    print(result.raise_for_status().json())
```

## Container

From the **repository root** run

```sh
docker build -t spendpulse .
docker run --rm -p 127.0.0.1:8501:8501 spendpulse
```

## Limits

The source is a historical telecom snapshot. A one-month charge is a proxy for exposure. Plan changes can create combinations rarely seen in training. Validate on a recent cohort and run a randomized campaign before using these estimates for decisions. Review demographic features and error disparities before any real deployment.
