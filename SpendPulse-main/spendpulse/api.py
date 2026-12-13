"""Optional, local-only JSON interface for the same model as the dashboard."""

from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .scoring import MODELS, score, optimize

app = FastAPI(title="SpendPulse", version="1.0")


@lru_cache(maxsize=1)
def artifact():
    return joblib.load(MODELS / "portfolio.joblib")


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    customers: list[dict[str, str | int | float | None]] = Field(min_length=1, max_length=1000)


class Campaign(Batch):
    budget: float = Field(ge=0, le=1e9, multiple_of=0.01)
    cost: float = Field(ge=0.01, le=1e9, multiple_of=0.01)
    capacity: int = Field(ge=0, le=1000)
    effectiveness: float = Field(ge=0, le=1)


def scored(body):
    try:
        return score(artifact()["pipeline"], pd.DataFrame(body.customers))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
def health():
    return {"status": "ready", "model": artifact()["metrics"]["selected"]}


@app.post("/predict")
def predict(body: Batch):
    """Return churn probabilities from 0 to 1, ranked by monthly exposure."""
    frame = scored(body)
    return frame[["customerID", "Risk", "Risk_Level", "Exposure"]].to_dict("records")


@app.post("/campaign")
def campaign(body: Campaign):
    """Uniform cost per contact. Effectiveness is an assumed fraction from 0 to 1."""
    df = optimize(scored(body), body.budget, body.cost, body.capacity, body.effectiveness)
    return {
        "simulated": True,
        "spend": round(len(df) * body.cost, 2),
        "contacts": df[["customerID", "Risk", "Exposure", "NetBenefit"]].to_dict("records"),
    }
