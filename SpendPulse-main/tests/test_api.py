from importlib.util import find_spec
import unittest
from spendpulse.scoring import split_data


@unittest.skipUnless(
    find_spec("fastapi") and find_spec("httpx"), "Optional API dependencies missing"
)
class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from spendpulse.api import app

        cls.client = TestClient(app)
        cls.customers = split_data()[1].head(5).drop(columns="Churn").to_dict("records")

    def test_scoring(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        response = self.client.post("/predict", json={"customers": self.customers})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()), 5)
        self.assertTrue(all(0 <= r["Risk"] <= 1 for r in response.json()))
        self.assertEqual(self.client.post("/predict", json={"customers": [{}]}).status_code, 422)

    def test_campaign(self):
        params = dict(customers=self.customers, budget=1, cost=1, capacity=2, effectiveness=1)
        response = self.client.post("/campaign", json=params)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["spend"], 1)
        self.assertEqual(self.client.post("/campaign", json=dict(params, cost=0)).status_code, 422)
