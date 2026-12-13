import unittest

import joblib
import numpy as np
import pandas as pd

from spendpulse.scoring import MODELS, optimize, score, split_data, validate


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = joblib.load(MODELS / "portfolio.joblib")["pipeline"]
        _, cls.test = split_data()

    def test_single_and_batch_are_identical(self):
        rows = self.test.iloc[:20]
        batch = score(self.pipeline, rows).set_index("customerID")
        for i in range(5):
            one = score(self.pipeline, rows.iloc[[i]]).iloc[0]
            self.assertAlmostEqual(one.Risk, batch.loc[one.customerID, "Risk"])
            self.assertAlmostEqual(one.Risk * one.MonthlyCharges, one.Exposure)

    def test_contract_changes_single_prediction(self):
        row = self.test.iloc[[0]]
        monthly = score(self.pipeline, row.assign(Contract="Month-to-month"))
        yearly = score(self.pipeline, row.assign(Contract="Two year"))
        self.assertNotAlmostEqual(monthly.Risk.item(), yearly.Risk.item())

    def test_missing_total_uses_training_median(self):
        rows = self.test.iloc[:10].copy()
        rows.loc[rows.index[0], "TotalCharges"] = " "
        one = score(self.pipeline, rows.iloc[[0]]).iloc[0]
        self.assertTrue(np.isfinite(one.Risk))
        batch = score(self.pipeline, rows).set_index("customerID")
        self.assertAlmostEqual(one.Risk, batch.loc[one.customerID, "Risk"])

    def test_bad_inputs(self):
        row = self.test.iloc[[0]]
        for invalid in (row.assign(PhoneService="No", MultipleLines="Yes"),
                        row.assign(InternetService="No", TechSupport="Yes"),
                        row.assign(MonthlyCharges=-1), row.assign(Contract="invalid"),
                        row.drop(columns="tenure"), row.iloc[:0]):
            with self.assertRaises(ValueError):
                validate(invalid)
        with self.assertRaises(ValueError):
            score(self.pipeline, pd.concat([row, row]))


class CampaignTests(unittest.TestCase):
    df = pd.DataFrame({"Exposure": [50, 10, 80, 40, 60]})

    def test_budget_and_capacity(self):
        plan = optimize(self.df, 29, 10, 10, .25)
        self.assertEqual(plan.index.tolist(), [2, 4])
        self.assertEqual(plan.NetBenefit.sum(), 15)
        self.assertEqual(len(optimize(self.df, 100, 10, 1, .25)), 1)

    def test_profitable_only(self):
        self.assertEqual(len(optimize(self.df, 100, 10, 10, .25)), 3)
        self.assertTrue(optimize(self.df, 100, 10, 10, 0).empty)
        self.assertTrue(optimize(self.df, 0, 10, 10, 1).empty)
        with self.assertRaises(ValueError):
            optimize(self.df, 100, 0, 10, 1)


if __name__ == "__main__":
    unittest.main()
