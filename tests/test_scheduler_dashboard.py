import datetime as dt
import json
import yaml
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

from dashboard_app import DASHBOARD_HTML, dispatch_request, main as dashboard_main
from paper_ledger import run_ledger
from scheduler_daemon import next_session_run, parse_args, run_once, run_scheduler, main as scheduler_main


NY = ZoneInfo("America/New_York")


class SchedulerTests(unittest.TestCase):
    def test_services_exit_if_prices_parent_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_prices = str(Path(directory) / "missing" / "prices.csv")
            self.assertEqual(dashboard_main([
                "--prices-file", missing_prices,
            ]), 1)
            self.assertEqual(scheduler_main([
                "--mode", "once", "--prices-file", missing_prices,
                "--runs-dir", str(Path(directory) / "runs"),
            ]), 1)

    def test_waiting_scheduler_retries_at_ten_minutes(self) -> None:
        now = dt.datetime(2024, 1, 3, 17, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            args = parse_args([
                "--mode", "once", "--session", "close",
                "--runs-dir", str(Path(directory) / "runs"),
            ])
            results = iter([
                {"state": "waiting_for_data"},
                {"state": "complete"},
            ])
            waits: list[float] = []
            with patch("scheduler_daemon.next_session_run", return_value=now), \
                    patch("scheduler_daemon.wait_until"):
                run_scheduler(
                    args, now_fn=lambda: now, sleeper=waits.append,
                    once_runner=lambda _: next(results),
                )
            self.assertEqual(waits, [600])

    def test_strategy_failure_marks_overall_status_partial(self) -> None:
        from strategies.registry import SPECS as ALL_SPECS
        now = dt.datetime(2026, 12, 12, 12, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            prices = root / "prices.csv"
            prices.write_text("date,ticker,close\n2026-12-11,AAA,10\n", encoding="utf-8")
            args = parse_args([
                "--mode", "once", "--session", "close",
                "--runs-dir", str(root / "runs"), "--prices-file", str(prices),
                "--strategies-dir", str(root / "data" / "strategies"),
            ])
            def fake_ledger(*values: object) -> dict[str, object]:
                if "bh_ew" in str(values[2]):
                    raise ValueError("synthetic strategy failure")
                return {"processed_days": 1}
            with patch("scheduler_daemon.SPECS", ALL_SPECS[:2]), \
                    patch("strategy_runner.run_strategy", return_value={"processed": 1}):
                result = run_once(args, now=now, ledger_runner=fake_ledger)
            self.assertEqual(result["state"], "partial")
    def test_compose_path_flags_are_absolute(self) -> None:
        compose_path = Path(__file__).parents[1] / "docker-compose.yml"
        document = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        for service_name in ("scheduler", "dashboard"):
            command = document["services"][service_name]["command"]
            pairs = dict(zip(command[2::2], command[3::2]))
            path_flags = {
                "--prices-file", "--strategies-dir", "--runs-dir",
                "--state-db", "--export-dir",
            } if service_name == "scheduler" else {"--prices-file"}
            for flag in path_flags:
                self.assertIn(flag, pairs)
                self.assertTrue(pairs[flag].startswith("/"), (service_name, flag, pairs[flag]))

    def test_next_session_uses_holiday_and_early_close_calendar(self) -> None:
        christmas = dt.datetime(2024, 12, 25, 10, 0, tzinfo=NY)
        next_open = next_session_run(christmas, "open", open_offset_minutes=5)
        self.assertEqual(next_open.date(), dt.date(2024, 12, 26))
        self.assertEqual((next_open.hour, next_open.minute), (9, 35))

        friday = dt.datetime(2024, 11, 29, 12, 0, tzinfo=NY)
        before_close = next_session_run(
            friday, "close", close_offset_minutes=-10
        )
        self.assertEqual((before_close.hour, before_close.minute), (12, 50))

    def test_session_offsets_are_signed_from_open_and_close(self) -> None:
        before_open = next_session_run(
            dt.datetime(2024, 12, 26, 9, 20, tzinfo=NY),
            "open", open_offset_minutes=-5,
        )
        self.assertEqual((before_open.hour, before_open.minute), (9, 25))
        after_close = next_session_run(
            dt.datetime(2024, 12, 26, 15, 50, tzinfo=NY),
            "close", close_offset_minutes=5,
        )
        self.assertEqual((after_close.hour, after_close.minute), (16, 5))

    def test_run_once_records_local_ledger_status_and_elapsed_time(self) -> None:
        now = dt.datetime(2026, 12, 12, 12, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parse_args([
                "--mode", "once", "--session", "close",
                "--runs-dir", str(root / "runs"),
                "--signals-file", str(root / "signals.csv"),
                "--prices-file", str(root / "prices.csv"),
                "--state-db", str(root / "state.sqlite"),
                "--export-dir", str(root / "exports"),
                "--strategies-dir", str(root / "not-created" / "strategies"),
            ])
            (root / "prices.csv").write_text(
                "date,ticker,close\n2026-12-11,AAA,10\n", encoding="utf-8"
            )
            received: dict[str, object] = {}

            def ledger(*values: object) -> dict[str, object]:
                received["args"] = values
                return {"processed_days": 1, "last_date": "2026-12-11"}

            status = run_once(args, now=now, ledger_runner=ledger)
            self.assertEqual(status["state"], "complete")
            self.assertGreaterEqual(status["elapsed_seconds"], 0)
            self.assertIn("args", received)
            saved = json.loads(
                (root / "runs" / "scheduler_status_close.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved["job"], "paper_ledger")
            self.assertEqual(saved["state"], "complete")

    def test_scheduler_rejects_naive_datetime(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            next_session_run(dt.datetime(2024, 12, 26, 9, 0), "open")

    def test_run_once_marks_stale_prices_waiting_for_data(self) -> None:
        now = dt.datetime(2024, 1, 3, 17, 0, tzinfo=NY)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            prices.write_text("date,ticker,close\n2024-01-02,AAA,10\n", encoding="utf-8")
            args = parse_args([
                "--mode", "once", "--session", "close",
                "--runs-dir", str(root / "runs"), "--prices-file", str(prices),
                "--strategies-dir", str(root / "strategies"),
            ])
            result = run_once(args, now=now)
            self.assertEqual(result["state"], "waiting_for_data")
            self.assertEqual(result["expected_price_date"], "2024-01-03")


class DashboardTests(unittest.TestCase):
    def test_html_has_local_dashboard_views_and_no_external_charts(self) -> None:
        self.assertIn('<canvas id="equity"', DASHBOARD_HTML)
        self.assertIn('<canvas id="drawdown"', DASHBOARD_HTML)
        self.assertIn('<canvas id="allocation"', DASHBOARD_HTML)
        self.assertIn("PAPER - NOT REAL MONEY", DASHBOARD_HTML)
        self.assertIn("Signal log", DASHBOARD_HTML)
        self.assertIn("Too short to judge", DASHBOARD_HTML)
        self.assertNotIn("https://", DASHBOARD_HTML)

    def test_routes_return_local_state_and_health(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status, content_type, body = dispatch_request(
                "/health", root / "runs", root / "paper.sqlite"
            )
            self.assertEqual(status, 200)
            self.assertIn("application/json", content_type)
            self.assertIn(json.loads(body)["status"], ("ok", "warning"))
            status, _, body = dispatch_request(
                "/api/state", root / "runs", root / "paper.sqlite"
            )
            self.assertEqual(status, 200)
            payload = json.loads(body)
            self.assertIn("paper", payload)
            self.assertIn("research", payload)
            status, content_type, _ = dispatch_request(
                "/missing", root / "runs", root / "paper.sqlite"
            )
            self.assertEqual((status, content_type), (404, "text/plain; charset=utf-8"))
            status, _, _ = dispatch_request(
                "/s/not-a-real-strategy", root / "runs", root / "paper.sqlite"
            )
            self.assertEqual(status, 404)

    def test_api_state_reads_populated_sqlite_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            prices.write_text(
                "date,ticker,close\n2024-01-02,AAA,10\n2024-01-03,AAA,11\n",
                encoding="utf-8",
            )
            signals.write_text(
                "date,info_date,ticker,target_weight\n2024-01-02,2024-01-01,AAA,0.5\n",
                encoding="utf-8",
            )
            state_db = root / "paper.sqlite"
            run_ledger(
                signals, prices, state_db, root / "exports",
                initial_cash=1000,
            )
            status, _, body = dispatch_request(
                "/api/state", root / "runs", state_db
            )
            payload = json.loads(body)
            self.assertEqual(status, 200)
            self.assertEqual(payload["paper"]["account"]["last_date"], "2024-01-03")
            self.assertAlmostEqual(payload["paper"]["account"]["equity"], 1050.0)
            self.assertEqual(payload["paper"]["positions"][0]["ticker"], "AAA")


if __name__ == "__main__":
    unittest.main()
