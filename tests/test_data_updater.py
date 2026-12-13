import datetime as dt
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from data_updater import update_prices


NY = ZoneInfo("America/New_York")


class DataUpdaterTests(unittest.TestCase):
    def test_end_exclusive_retry_and_atomic_success(self) -> None:
        now = dt.datetime(2024, 1, 3, 17, 0, tzinfo=NY)
        calls: list[str] = []
        waits: list[float] = []

        def fake_download(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
            calls.append(end)
            if len(calls) < 3:
                raise RuntimeError("temporary download failure")
            return pd.DataFrame([
                {"date": "2024-01-02", "ticker": "AAA", "close": 10},
                {"date": "2024-01-03", "ticker": "AAA", "close": 11},
            ])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prices.csv"
            self.assertTrue(update_prices(
                ("AAA",), "2024-01-01", output, now=now,
                downloader=fake_download, sleeper=waits.append,
            ))
            self.assertEqual(calls, ["2024-01-04"] * 3)
            self.assertEqual(waits, [600, 600])
            self.assertEqual(pd.read_csv(output)["date"].max(), "2024-01-03")
            self.assertEqual(
                list(pd.read_csv(output).columns),
                ["date", "ticker", "close", "adj_close", "dividend", "volume"],
            )

    def test_stale_download_preserves_previous_file(self) -> None:
        now = dt.datetime(2024, 1, 3, 17, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prices.csv"
            output.write_text("old file", encoding="utf-8")
            calls: list[str] = []
            waits: list[float] = []
            def fake_download(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
                calls.append(end)
                return pd.DataFrame([{"date": "2024-01-02", "ticker": "AAA", "close": 10}])
            self.assertFalse(update_prices(
                ("AAA",), "2024-01-01", output, now=now,
                downloader=fake_download, sleeper=waits.append,
            ))
            self.assertEqual(len(calls), 16)
            self.assertEqual(waits, [600] * 15)
            self.assertEqual(output.read_text(encoding="utf-8"), "old file")

    def test_non_trading_day_does_not_run_retry_window(self) -> None:
        now = dt.datetime(2024, 1, 6, 12, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prices.csv"
            calls: list[str] = []
            waits: list[float] = []

            def fake_download(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
                calls.append(end)
                return pd.DataFrame([
                    {"date": "2024-01-05", "ticker": "AAA", "close": 10}
                ])

            self.assertTrue(update_prices(
                ("AAA",), "2024-01-01", output, now=now,
                downloader=fake_download, sleeper=waits.append,
            ))
            self.assertEqual(len(calls), 1)
            self.assertEqual(waits, [])


if __name__ == "__main__":
    unittest.main()
