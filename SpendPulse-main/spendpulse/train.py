"""Run python spendpulse/train.py from the project root."""

import json
import hashlib

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from .scoring import DATA, MODELS, NUMERIC, OPTIONS, SEED, split_data, validate
else:
    from scoring import DATA, MODELS, NUMERIC, OPTIONS, SEED, split_data, validate


def build_pipeline(model):
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prep = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            ("binary", "passthrough", ["SeniorCitizen"]),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(OPTIONS),
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", prep), ("model", model)])


def main():
    train, test = split_data()
    x, y = validate(train), train.Churn.eq("Yes").astype(int)
    models = {
        "Logistic regression": build_pipeline(LogisticRegression(max_iter=1000)),
        "Regularized logistic": build_pipeline(LogisticRegression(C=0.1, max_iter=1000)),
        "Calibrated logistic": CalibratedClassifierCV(
            build_pipeline(LogisticRegression(max_iter=1000)),
            cv=3,
            method="sigmoid",
            ensemble=False,
        ),
        "Random forest": build_pipeline(
            RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=2)
        ),
        "Gradient boosting": build_pipeline(
            HistGradientBoostingClassifier(
                random_state=SEED, max_leaf_nodes=8, learning_rate=0.06, l2_regularization=2
            )
        ),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    losses, oof, results = {}, {}, {}
    for name, model in models.items():
        p = cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
        oof[name] = p
        scores = [brier_score_loss(y.iloc[i], p[i]) for _, i in folds.split(x, y)]
        losses[name] = float(np.mean(scores))
        results[name] = dict(
            Brier=losses[name],
            SE=float(np.std(scores, ddof=1) / np.sqrt(5)),
            AUC=roc_auc_score(y, p),
            AP=average_precision_score(y, p),
        )
    # Prefer a simple, directly explainable pipeline within one SE of the best.
    best = min(losses, key=losses.get)
    selected = next(k for k in models if losses[k] <= losses[best] + results[best]["SE"])
    pipeline = models[selected].fit(x, y)
    grid = np.arange(1, 100) / 100
    threshold = float(max(grid, key=lambda t: f1_score(y, oof[selected] >= t)))
    truth = test.Churn.eq("Yes").astype(int)
    probs = pipeline.predict_proba(validate(test))[:, 1]
    pred = probs >= 0.5
    top = truth.iloc[np.argsort(-probs, kind="stable")[:100]]
    rng = np.random.default_rng(SEED)
    boot = [
        roc_auc_score(truth.iloc[idx], probs[idx])
        for idx in rng.integers(len(test), size=(500, len(test)))
    ]
    metrics = {
        "selected": selected,
        "cv_brier": losses,
        "test_rows": len(test),
        "cv": results,
        "train_rows": len(train),
        "threshold": threshold,
        "sha256": hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "auc_interval": np.percentile(boot, [2.5, 97.5]).tolist(),
        "average_precision": average_precision_score(truth, probs),
        "tuned_recall": recall_score(truth, probs >= threshold),
        "tuned_precision": precision_score(truth, probs >= threshold),
        "tuned_f1": f1_score(truth, probs >= threshold),
        "roc_auc": roc_auc_score(truth, probs),
        "brier": brier_score_loss(truth, probs),
        "accuracy": accuracy_score(truth, pred),
        "precision": precision_score(truth, pred),
        "recall": recall_score(truth, pred),
        "f1": f1_score(truth, pred),
        "observed_rate": truth.mean(),
        "mean_probability": probs.mean(),
        "top_100_churners": int(top.sum()),
        "lift_at_100": top.mean() / truth.mean(),
    }
    MODELS.mkdir(exist_ok=True)
    base = (
        pipeline.calibrated_classifiers_[0].estimator
        if isinstance(pipeline, CalibratedClassifierCV)
        else pipeline
    )
    joblib.dump(
        {
            "pipeline": pipeline,
            "background": base[0].transform(x.sample(100, random_state=SEED)),
            "metrics": metrics,
        },
        MODELS / "portfolio.joblib",
        compress=3,
    )
    report = json.dumps(metrics, indent=2)
    (MODELS / "metrics.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
