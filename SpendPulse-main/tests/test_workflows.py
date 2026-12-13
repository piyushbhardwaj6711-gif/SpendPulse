import io
import hashlib
import unittest
import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from spendpulse.analytics import (
    compare_strategies,
    contributions,
    distribution_shift,
    segments,
    threshold_stats,
)
from spendpulse.scoring import (
    DATA,
    ROOT,
    MODELS,
    FEATURES,
    export_csv,
    optimize,
    parse_upload,
    score,
    split_data,
)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(MODELS / "portfolio.joblib")
        cls.pipeline = cls.bundle["pipeline"]
        cls.train, cls.test = split_data()
        cls.df = score(cls.pipeline, cls.test)

    def test_scores_ignore_target_and_extra_columns(self):
        parsed = parse_upload(
            self.test.iloc[:10]
            .assign(Churn="Yes", Notes="private")
            .to_csv(index=False, sep="\t")
            .encode()
        )
        self.assertNotIn("Churn", parsed)
        self.assertNotIn("Notes", parsed)
        expected = score(self.pipeline, self.test.iloc[:10])
        np.testing.assert_allclose(score(self.pipeline, parsed).Risk, expected.Risk)

    def test_bad_files(self):
        for contents in [b"", b"id,id\na,b", b"a,b\nc", b"a,b\n1,2,3", b"a,b\nc,\x00"]:
            with self.assertRaises(ValueError):
                parse_upload(contents)

    def test_safe_export(self):
        frame = self.test.iloc[[0]].assign(customerID="=1+2", Notes="private", NetBenefit=1000)
        exported = pd.read_csv(io.StringIO(export_csv(score(self.pipeline, frame))))
        self.assertEqual(exported.customerID[0], "'=1+2")
        self.assertNotIn("Notes", exported)
        self.assertNotIn("NetBenefit", exported)
        self.assertTrue(exported.Churn_Probability.between(0, 100).all())

    def test_shap_reconstruction(self):
        for i in [0, 100, -1]:
            raw = self.df.iloc[[i]][FEATURES]
            values, base, units = contributions(self.bundle, raw)
            self.assertEqual(len(values), len(FEATURES))
            score_sum = base + values.sum()
            reconstructed = 1 / (1 + np.exp(-score_sum)) if units == "log-odds" else score_sum
            self.assertAlmostEqual(reconstructed, self.df.iloc[i].Risk, places=6)

    def test_strategies_and_cents(self):
        options = compare_strategies(self.df, 50, 10, 0.25)
        self.assertGreaterEqual(options.iloc[2], options.iloc[1])
        self.assertAlmostEqual(
            options.iloc[2], optimize(self.df, 500, 10, 50, 0.25).NetBenefit.sum()
        )
        self.assertEqual(len(optimize(self.df, 0.30, 0.10, 100, 0.25)), 3)

    def test_analytics(self):
        self.assertAlmostEqual(distribution_shift(self.train, self.train).max(), 0)
        for col in ["Contract", "PaymentMethod", "InternetService", "Tenure"]:
            stats = segments(self.df, col)
            self.assertEqual(stats.customers.sum(), len(self.df))
            self.assertAlmostEqual(stats.exposure.sum(), self.df.Exposure.sum())

    def test_metrics_match_current_artifact(self):
        truth = self.df.customerID.map(self.test.set_index("customerID").Churn).eq("Yes")
        m = self.bundle["metrics"]
        stats = threshold_stats(truth, self.df.Risk, m["threshold"])
        self.assertAlmostEqual(stats["recall"], m["tuned_recall"])
        self.assertEqual(
            truth.loc[self.df.nlargest(100, "Risk").index].sum(), m["top_100_churners"]
        )
        self.assertAlmostEqual(((truth.astype(float) - self.df.Risk) ** 2).mean(), m["brier"])

    def test_dataset_and_report_provenance(self):
        import json

        m = self.bundle["metrics"]
        self.assertEqual(m, json.loads((MODELS / "metrics.json").read_text(encoding="utf-8")))
        self.assertEqual(
            m["sha256"], hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        )
        self.assertFalse(set(self.train.customerID) & set(self.test.customerID))

    def test_ui(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)

        def widget(items, label):
            return next(item for item in items if item.label == label)

        widget(app.selectbox, "Proposed contract").select("Two year").run()
        self.assertFalse(app.exception)
        self.assertNotEqual(
            widget(app.metric, "Current risk").value, widget(app.metric, "Scenario risk").value
        )
        widget(app.number_input, "Budget ($)").set_value(0).run()
        self.assertEqual(widget(app.metric, "Selected customers").value, "0")
        app.selectbox(key="band").select("High").run()
        self.assertFalse(app.exception)
        self.assertEqual(
            widget(app.metric, "Customers").value, str((self.df.Risk_Level == "High").sum())
        )
        widget(app.radio, "Profile source").set_value("Manual entry").run()
        self.assertFalse(app.exception)
        widget(app.selectbox, "Internet service").select("No").run()
        self.assertFalse(app.exception)
