import unittest

import pandas as pd

from data_loader import load_demo_data
from engine import calculate_beast_scores


class DemoDataTests(unittest.TestCase):
    def setUp(self):
        self.demo = load_demo_data()

    def test_fixture_is_explicitly_demo_and_complete(self):
        self.assertTrue(self.demo["is_demo"])
        self.assertEqual(self.demo["ticker"], "AAPL")
        self.assertEqual(self.demo["as_of"], "2024-11-29")
        self.assertGreaterEqual(len(self.demo["income_statement"].columns), 4)
        self.assertFalse(self.demo["price_history"].empty)

    def test_fixture_supports_core_statement_inputs(self):
        required_income = {"Total Revenue", "Gross Profit", "Net Income", "EBIT", "Diluted EPS"}
        required_balance = {"Total Assets", "Total Debt", "Stockholders Equity", "Ordinary Shares Number"}
        required_cash = {"Operating Cash Flow", "Free Cash Flow"}
        self.assertTrue(required_income.issubset(self.demo["income_statement"].index))
        self.assertTrue(required_balance.issubset(self.demo["balance_sheet"].index))
        self.assertTrue(required_cash.issubset(self.demo["cash_flow"].index))

    def test_deterministic_engine_scores_demo_packet(self):
        packet = {
            "rev_growth": 2.25,
            "ebitda_growth": 3.87,
            "eps_growth": 2.7,
            "fcf_growth": 5.4,
            "gross_margin": 46.2,
            "op_margin": 31.5,
            "fcf_margin": 27.8,
            "roic": 45.0,
            "f_score": 7,
            "debt_eq": 1.87,
            "altman_z": 8.0,
            "peg": 2.2,
            "forward_pe": 30.5,
            "ps_ratio": 9.17,
            "p_fcf": 33.0,
            "fcf_yield": 3.0,
            "price_to_graham": 4.0,
            "share_growth": -3.6,
            "current_price": 237.33,
            "market_cap": 3.587e12,
            "fcf": 1.08807e11,
        }
        result = calculate_beast_scores(packet, "Technology")
        self.assertFalse(pd.isna(result["final"]))
        self.assertIn("label", result)
        self.assertIsNotNone(result["dcf_base"])


if __name__ == "__main__":
    unittest.main()
