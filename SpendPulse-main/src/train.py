"""Run python src/train.py from the project root."""
import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from .scoring import MODELS, NUMERIC, OPTIONS, SEED, split_data, validate
else:
    from scoring import MODELS, NUMERIC, OPTIONS, SEED, split_data, validate


def build_pipeline(model):
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("binary", "passthrough", ["SeniorCitizen"]),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(OPTIONS)),
    ], verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", model)])


def main():
    train, test = split_data()
    x, y = validate(train), train.Churn.eq("Yes").astype(int)
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=200, max_depth=10,
                                                 random_state=SEED, n_jobs=-1),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    losses = {}
    for name, model in models.items():
        scores = cross_val_score(build_pipeline(model), x, y, cv=folds, scoring="neg_brier_score")
        losses[name] = float(-scores.mean())
    selected = min(losses, key=losses.get)
    pipeline = build_pipeline(models[selected]).fit(x, y)
    truth = test.Churn.eq("Yes").astype(int)
    probs = pipeline.predict_proba(validate(test))[:, 1]
    pred = probs >= .5
    top = truth.iloc[np.argsort(-probs)[:100]]
    metrics = {
        "selected": selected, "cv_brier": losses, "test_rows": len(test),
        "roc_auc": roc_auc_score(truth, probs), "brier": brier_score_loss(truth, probs),
        "accuracy": accuracy_score(truth, pred), "precision": precision_score(truth, pred),
        "recall": recall_score(truth, pred), "f1": f1_score(truth, pred),
        "observed_rate": truth.mean(), "mean_probability": probs.mean(),
        "top_100_churners": int(top.sum()), "lift_at_100": top.mean() / truth.mean(),
    }
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "background": pipeline[0].transform(
        x.sample(100, random_state=SEED)), "metrics": metrics}, MODELS / "portfolio.joblib", compress=3)
    report = json.dumps(metrics, indent=2)
    (MODELS / "metrics.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
