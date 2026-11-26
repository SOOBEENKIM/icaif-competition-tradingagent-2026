"""실제 관측된 가격 오류 및 공시 시점 경계의 회귀 검사. 네트워크 미사용."""
import unittest

from collect_sec import conservative_available_at
from collect_twelvedata import validate_bar


class DataBoundaryTests(unittest.TestCase):
    def test_fiscal_period_does_not_make_information_early(self):
        self.assertEqual(conservative_available_at({"reportDate": "2020-12-31", "filingDate": "2021-02-01", "acceptanceDateTime": "2021-02-01T19:00:00Z"}), "2021-02-02T05:00:00+00:00")

    def test_dst_and_late_acceptance(self):
        self.assertEqual(conservative_available_at({"filingDate": "2021-06-01", "acceptanceDateTime": "2021-06-01T19:00:00Z"}), "2021-06-02T04:00:00+00:00")
        self.assertEqual(conservative_available_at({"filingDate": "2021-06-01", "acceptanceDateTime": "2021-06-02T10:00:00Z"}), "2021-06-02T10:05:00+00:00")

    def test_unknown_acceptance_excluded(self):
        self.assertIsNone(conservative_available_at({"filingDate": "2021-06-01"}))
        self.assertIsNone(conservative_available_at({"filingDate": "2021-06-01", "acceptanceDateTime": "2021-06-01T19:00:00"}))

    def test_invalid_ohlc_not_repaired(self):
        row = {"open": "420.010010", "high": "424.92499", "low": "419.38000", "close": "424.92999"}
        original = row.copy()
        with self.assertRaises(ValueError):
            validate_bar(row)
        self.assertEqual(row, original)

    def test_valid_and_nonfinite_prices(self):
        validate_bar({"open": "1", "high": "2", "low": "1", "close": "2", "volume": "0"})
        with self.assertRaises(ValueError):
            validate_bar({"open": "NaN", "high": "2", "low": "1", "close": "2"})


if __name__ == "__main__":
    unittest.main()
