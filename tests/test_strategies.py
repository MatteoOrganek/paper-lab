import importlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from strategies.registry import BY_ID, spec_hash
from strategies.rsi2_reversion import (
    target_weight_history as rsi2_reference_history,
    target_weights as rsi2_reference,
)
from strategies.trend_252 import target_weights as trend252
from strategies.trend_sma200 import target_weights as trendsma
from ml_core import build_model_features
from strategy_runner import (
    _precompute_rsi2_weights, _precompute_trend_weights, _strategy_history,
    is_rebalance_day, run_strategy, write_signal_day,
)


class StrategyTests(unittest.TestCase):
    def _history(self, days: int = 320) -> pd.DataFrame:
        dates = pd.bdate_range("2026-01-02", periods=days)
        rows = []
        for ticker, offset in [(ticker, index) for index, ticker in enumerate(("SPY","QQQ","IWM","EFA","EEM","TLT","GLD"))]:
            for index, date in enumerate(dates):
                close = 100 * (1.001 ** (index + offset)) if index % 400 < 350 else 100
                rows.append({"date": date, "ticker": ticker, "close": close})
        return pd.DataFrame(rows)

    def test_causality_weights_and_spec_hash(self) -> None:
        history = self._history()
        as_of = pd.Timestamp("2024-02-01")
        full = trend252(history, as_of, BY_ID["trend_252"])
        truncated = trend252(history[history["date"] <= as_of], as_of, BY_ID["trend_252"])
        self.assertEqual(full, truncated)
        self.assertLessEqual(sum(truncated.values()), 1.0000001)
        changed = BY_ID["trend_252"].__class__(
            **{**BY_ID["trend_252"].__dict__, "params": {"lookback": 253}}
        )
        self.assertNotEqual(spec_hash(BY_ID["trend_252"]), spec_hash(changed))

    def test_runner_is_idempotent_and_isolated(self) -> None:
        history = self._history()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            history.to_csv(prices, index=False)
            strategies = root / "strategies"
            first = run_strategy("trend_252", prices, strategies)
            signals = strategies / "trend_252" / "signals.csv"
            before = signals.read_bytes()
            second = run_strategy("trend_252", prices, strategies)
            self.assertGreater(first["appended"], 0)
            self.assertEqual(second["appended"], 0)
            self.assertEqual(signals.read_bytes(), before)
            frame = pd.read_csv(signals)
            self.assertIn("info_date", frame.columns)
            self.assertTrue((pd.to_datetime(frame["info_date"]) < pd.to_datetime(frame["date"])).all())
            self.assertEqual(len(frame.groupby("date").first()), len(frame["date"].unique()))
            self.assertTrue((frame.groupby("date").size() == len(BY_ID["trend_252"].universe)).all())
            pending = pd.read_json(
                strategies / "trend_252" / "pending_targets.json", typ="series"
            )
            self.assertIn("info_date", pending)
            self.assertGreaterEqual(
                pd.to_datetime(frame["date"]).min().date(),
                pd.Timestamp(BY_ID["trend_252"].started_on).date(),
            )

    def test_replay_outputs_to_separate_tree(self) -> None:
        history = self._history()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            history.to_csv(prices, index=False)
            replay_root = root / "replay"
            run_strategy("trend_252", prices, replay_root, replay=True)
            self.assertTrue((replay_root / "trend_252" / "signals.csv").is_file())
            self.assertFalse((root / "strategies" / "trend_252" / "signals.csv").exists())

    def test_golden_trend_positions_on_synthetic_series(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=300)
        rows = []
        for ticker in ("SPY", "QQQ"):
            up = ticker == "SPY"
            for index, date in enumerate(dates):
                close = 100 * (1.002 if up else 0.998) ** index
                rows.append({"date": date, "ticker": ticker, "close": close})
        history = pd.DataFrame(rows)
        as_of = dates[-1]
        trend = trend252(history, as_of, BY_ID["trend_252"])
        sma = trendsma(history, as_of, BY_ID["trend_sma200"])
        self.assertIn("SPY", trend)
        self.assertNotIn("QQQ", trend)
        self.assertIn("SPY", sma)
        self.assertNotIn("QQQ", sma)

    def test_precomputed_trend_weights_match_pure_strategy_outputs(self) -> None:
        history = self._history()
        for spec_id, function in (("trend_252", trend252), ("trend_sma200", trendsma)):
            spec = BY_ID[spec_id]
            precomputed = _precompute_trend_weights(history, spec_id, spec)
            for as_of in (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-01")):
                truncated = history[history["date"] <= as_of]
                self.assertEqual(precomputed[as_of], function(truncated, as_of, spec))

    def test_first_signal_rebalances_before_calendar_boundary(self) -> None:
        schedule = mcal.get_calendar("NYSE").schedule(
            start_date="2025-01-01", end_date="2026-03-31"
        )
        dates = pd.DatetimeIndex(schedule.index).tz_localize(None)
        first = pd.Timestamp("2026-02-11")
        self.assertIn(first, dates)
        first_index = dates.get_loc(first)
        dates = dates[:first_index + 2]
        history = self._calendar_history(dates)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            history.to_csv(prices, index=False)
            for spec_id in ("bh_ew", "dual_momentum"):
                result = run_strategy(
                    spec_id, prices, root / "replay", replay=True,
                    start_date=first.strftime("%Y-%m-%d"),
                )
                self.assertGreater(result["appended"], 0)
                signals = pd.read_csv(root / "replay" / spec_id / "signals.csv")
                first_rows = signals[signals["date"] == first.strftime("%Y-%m-%d")]
                next_rows = signals[
                    signals["date"] == dates[first_index + 1].strftime("%Y-%m-%d")
                ]
                self.assertEqual(set(first_rows["action"]), {"target"})
                self.assertEqual(set(next_rows["action"]), {"hold"})
                pending = json.loads(
                    (root / "replay" / spec_id / "pending_targets.json").read_text()
                )
                self.assertEqual(pending["action"], "hold")
                first_targets = {
                    row.ticker: float(row.target_weight)
                    for row in first_rows.itertuples()
                }
                self.assertEqual(pending["weights"], first_targets)

    def test_pending_preview_flags_initial_purchase_when_no_target_exists(self) -> None:
        history = self._history(10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            history.to_csv(prices, index=False)
            output = root / "replay"
            run_strategy(
                "bh_ew", prices, output, replay=True, start_date="2030-01-01"
            )
            pending = json.loads(
                (output / "bh_ew" / "pending_targets.json").read_text()
            )
            self.assertTrue(pending["initial_purchase_on_first_session"])
            self.assertEqual(pending["message"], "initial purchase on first session")
            self.assertFalse((output / "bh_ew" / "signals.csv").exists())

    def test_rsi2_precomputation_matches_reference_each_session(self) -> None:
        schedule = mcal.get_calendar("NYSE").schedule(
            start_date="2010-01-01", end_date="2026-12-31"
        )
        dates = pd.DatetimeIndex(schedule.index).tz_localize(None)
        index = np.arange(len(dates), dtype=float)
        rows = []
        for offset, ticker in enumerate(BY_ID["rsi2_reversion"].universe):
            close = 100 + offset + index * 0.02 + np.sin(index / 4 + offset) * 2
            rows.extend(
                {"date": day, "ticker": ticker, "close": value}
                for day, value in zip(dates, close)
            )
        history = pd.DataFrame(rows)
        spec = BY_ID["rsi2_reversion"]
        precomputed = _precompute_rsi2_weights(history, spec)
        reference = rsi2_reference_history(history, spec)
        self.assertEqual(precomputed, reference)
        for day in (dates[199], dates[200], dates[-1]):
            self.assertEqual(precomputed[pd.Timestamp(day)], rsi2_reference(history, day, spec))

    def test_runner_windows_preserve_all_enabled_strategy_targets(self) -> None:
        schedule = mcal.get_calendar("NYSE").schedule(
            start_date="2010-01-01", end_date="2013-01-01"
        )
        dates = pd.DatetimeIndex(schedule.index).tz_localize(None)
        history = self._calendar_history(dates)
        groups = {
            ticker: group.reset_index(drop=True)
            for ticker, group in history.groupby("ticker", sort=False)
        }
        date_arrays = {
            ticker: group["date"].to_numpy(dtype="datetime64[ns]")
            for ticker, group in groups.items()
        }
        sample = np.random.default_rng(42).choice(
            np.arange(350, len(dates)), size=50, replace=False
        )
        sample.sort()
        with tempfile.TemporaryDirectory() as directory:
            ml_features = build_model_features(history)
            for spec in (item for item in BY_ID.values() if item.enabled):
                module = importlib.import_module(f"strategies.{spec.id}")
                cache_dir = Path(directory) / spec.id
                for index in sample:
                    as_of = pd.Timestamp(dates[index])
                    window = _strategy_history(
                        groups, date_arrays, as_of, spec.id, spec
                    )
                    full = history[history["date"] <= as_of]
                    if spec.id in ("ml_logit", "ml_gbm"):
                        pd.testing.assert_frame_equal(
                            full.sort_values(["ticker", "date"]).reset_index(drop=True),
                            window.sort_values(["ticker", "date"]).reset_index(drop=True),
                        )
                        full_targets = module.target_weights(
                            full, as_of, spec, cache_dir,
                            precomputed_features=ml_features,
                        )
                        window_targets = module.target_weights(
                            window, as_of, spec, cache_dir,
                            precomputed_features=ml_features,
                        )
                    else:
                        full_targets = module.target_weights(full, as_of, spec)
                        window_targets = module.target_weights(window, as_of, spec)
                    self.assertEqual(
                        full_targets, window_targets,
                        f"{spec.id} differs at {as_of.date()}",
                    )

    def _calendar_history(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        values = np.arange(len(dates), dtype=float)
        rows = []
        for offset, ticker in enumerate(BY_ID["bh_ew"].universe):
            close = 100 + offset + values * 0.04 + np.sin(values / 9 + offset) * 2
            rows.extend(
                {"date": day, "ticker": ticker, "close": value}
                for day, value in zip(dates, close)
            )
        return pd.DataFrame(rows)

    def test_monthly_and_quarterly_rebalance_calendar(self) -> None:
        self.assertTrue(is_rebalance_day(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-01-31"), "monthly"))
        self.assertFalse(is_rebalance_day(pd.Timestamp("2024-02-02"), pd.Timestamp("2024-02-01"), "monthly"))
        self.assertTrue(is_rebalance_day(pd.Timestamp("2024-04-01"), pd.Timestamp("2024-03-28"), "quarterly"))

    def test_signal_day_write_is_atomic_and_emits_full_universe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            count = write_signal_day(
                path, pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-02"),
                ("AAA", "BBB"), {"AAA": 0.5}, "sample", "target",
            )
            before = path.read_bytes()
            self.assertEqual(count, 2)
            self.assertEqual(write_signal_day(
                path, pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-02"),
                ("AAA", "BBB"), {"AAA": 0.5}, "sample", "target",
            ), 0)
            self.assertEqual(path.read_bytes(), before)
            frame = pd.read_csv(path)
            self.assertEqual(list(frame["ticker"]), ["AAA", "BBB"])


if __name__ == "__main__":
    unittest.main()
