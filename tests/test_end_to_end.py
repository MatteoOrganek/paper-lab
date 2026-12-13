import datetime as dt
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from data_updater import update_prices
from dashboard_app import dispatch_request
from scheduler_daemon import parse_args, run_once
from strategies.registry import SPECS


NY = ZoneInfo("America/New_York")


class PipelineEndToEndTests(unittest.TestCase):
    def test_fake_updater_scheduler_and_strategy_api(self) -> None:
        end_session = pd.Timestamp("2026-12-14")
        schedule = mcal.get_calendar("NYSE").schedule(
            start_date="2025-01-02", end_date=end_session.date()
        )
        dates = [pd.Timestamp(day).date() for day in schedule.index]
        tickers = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "BIL")

        def fake_download(
            requested: tuple[str, ...], start: str, end: str
        ) -> pd.DataFrame:
            rows = []
            for ticker_index, ticker in enumerate(requested):
                for index, day in enumerate(dates):
                    close = 80 + ticker_index * 5 + index * (0.03 + ticker_index * 0.001)
                    close += np.sin(index / (9 + ticker_index)) * 1.5
                    rows.append({
                        "date": day.isoformat(), "ticker": ticker, "close": close,
                        "adj_close": close, "dividend": 0.0,
                        "volume": 500_000 + index * 100 + ticker_index * 1000
                        + abs(np.sin(index / 7)) * 20_000,
                    })
            return pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            prices_file = data_dir / "prices.csv"
            self.assertTrue(update_prices(
                tickers, "2025-01-02", prices_file,
                now=dt.datetime(2026, 12, 14, 17, 0, tzinfo=NY),
                downloader=fake_download, sleeper=lambda _: None,
            ))
            strategies_dir = data_dir / "strategies"
            runs_dir = root / "runs"
            args = parse_args([
                "--mode", "once", "--session", "close",
                "--prices-file", str(prices_file),
                "--strategies-dir", str(strategies_dir),
                "--runs-dir", str(runs_dir),
                "--state-db", str(data_dir / "paper_state.sqlite"),
                "--export-dir", str(data_dir / "exports"),
                "--cash-ticker", "BIL",
            ])
            result = run_once(
                args, now=dt.datetime(2026, 12, 14, 17, 0, tzinfo=NY)
            )
            self.assertEqual(result["state"], "complete")
            for spec in SPECS:
                if spec.enabled:
                    self.assertTrue(
                        (strategies_dir / spec.id / "paper_state.sqlite").is_file(),
                        spec.id,
                    )
            status, _, body = dispatch_request(
                "/api/strategy/bh_ew", runs_dir,
                data_dir / "paper_state.sqlite", prices_file,
            )
            self.assertEqual(status, 200)
            payload = __import__("json").loads(body)
            self.assertTrue(payload["paper"]["equity"])
            self.assertGreater(payload["kpis"]["equity"], 0)


if __name__ == "__main__":
    unittest.main()
