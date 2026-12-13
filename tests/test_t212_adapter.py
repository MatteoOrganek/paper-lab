import datetime as dt
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any

from t212_adapter import (
    SQLiteLedger,
    T212Client,
    T212Error,
    build_order_plan,
    execute_targets,
    make_intent_id,
)


class FakeResponse:
    def __init__(self, value: Any, status: int = 200):
        self.payload = json.dumps(value).encode("utf-8")
        self.status = status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def write_target(path: Path, now: dt.datetime) -> None:
    stamp = now.astimezone(dt.timezone.utc).isoformat()
    path.write_text(json.dumps({
        "as_of": stamp,
        "targets": [{
            "ticker": "AAPL_US_EQ",
            "weight": 0.25,
            "reference_price": 100.0,
            "price_currency": "USD",
            "fx_to_account": 1.0,
            "price_as_of": stamp,
        }],
        "dry_run_snapshot": {
            "portfolio_value": 1000.0,
            "currency": "USD",
            "available_cash": 1000.0,
            "positions": {},
        },
    }), encoding="utf-8")


class AdapterTests(unittest.TestCase):
    def test_raw_order_post_is_blocked_without_explicit_demo_arming(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = SQLiteLedger(Path(directory) / "state.sqlite3")
            calls = 0

            def no_http(request: Any, timeout: int) -> FakeResponse:
                nonlocal calls
                calls += 1
                self.fail(
                    f"Unarmed request reached {request.full_url} with timeout {timeout}."
                )
                return FakeResponse({})

            client = T212Client(
                "key", "secret", ledger, opener=no_http,
                rate_intervals={"/equity/orders/market": 0},
            )
            with self.assertRaisesRegex(T212Error, "explicit Demo"):
                client.request(
                    "POST", "/equity/orders/market",
                    {"ticker": "AAPL_US_EQ", "quantity": 1},
                )
            self.assertEqual(calls, 0)

    def test_dry_run_uses_snapshot_and_never_opens_http(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            target_file = Path(directory) / "targets.json"
            write_target(target_file, now)
            ledger = SQLiteLedger(Path(directory) / "state.sqlite3")

            def no_http(request: Any, timeout: int) -> None:
                self.fail(
                    f"Dry-run made HTTP request to {request.full_url} with timeout {timeout}."
                )

            client = T212Client(
                "key", "secret", ledger, opener=no_http,
                rate_intervals={endpoint: 0 for endpoint in (
                    "/equity/account/summary", "/equity/positions",
                    "/equity/metadata/instruments", "/equity/orders/market",
                )},
            )
            result = execute_targets(
                target_file, ledger, now=now, client=client,
            )
            self.assertEqual(result["mode"], "dry_run")
            self.assertEqual(result["orders"][0]["status"], "DRY_RUN")
            self.assertEqual(result["orders"][0]["quantity"], 2.5)

    def test_full_demo_flow_uses_only_demo_endpoints_and_posts_once(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            target_file = Path(directory) / "targets.json"
            write_target(target_file, now)
            ledger = SQLiteLedger(Path(directory) / "state.sqlite3")
            replies = [
                {"totalValue": 1000.0, "currency": "USD",
                 "cash": {"availableToTrade": 1000.0}},
                [],
                [{"ticker": "AAPL_US_EQ", "currencyCode": "USD",
                  "maxOpenQuantity": 1000}],
                {"id": 123, "ticker": "AAPL_US_EQ", "quantity": 2.5,
                 "status": "NEW"},
            ]
            requests = []

            def fake_open(request: Any, timeout: int) -> FakeResponse:
                self.assertEqual(timeout, 20)
                requests.append(request)
                return FakeResponse(replies.pop(0))

            intervals = {
                "/equity/account/summary": 0,
                "/equity/positions": 0,
                "/equity/metadata/instruments": 0,
                "/equity/orders/market": 0,
            }
            client = T212Client(
                "demo-key", "demo-secret", ledger, opener=fake_open,
                sleeper=lambda _: None, rate_intervals=intervals,
                env="demo", arm_demo_orders=True,
            )
            result = execute_targets(
                target_file, ledger, now=now, env="demo", arm_demo_orders=True,
                api_key="demo-key", api_secret="demo-secret", run_id="2026-12-12-open",
                client=client,
            )
            self.assertEqual(result["mode"], "demo_armed")
            self.assertEqual(result["orders"][0]["status"], "ACKNOWLEDGED")
            self.assertEqual(len(requests), 4)
            self.assertTrue(all(
                request.full_url.startswith("https://demo.trading212.com/api/v0/")
                for request in requests
            ))
            self.assertTrue(all(request.get_header("Authorization") for request in requests))
            self.assertEqual(requests[-1].method, "POST")
            self.assertEqual(json.loads(requests[-1].data)["quantity"], 2.5)
            self.assertFalse(ledger.claim_order(
                result["orders"][0]["intent_id"], "AAPL_US_EQ", 2.5
            ))

    def test_duplicate_and_uncertain_orders_are_not_retried(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = SQLiteLedger(Path(directory) / "state.sqlite3")
            attempts = 0

            def fail_once(request: Any, timeout: int) -> None:
                nonlocal attempts
                self.assertTrue(request.full_url)
                self.assertEqual(timeout, 20)
                attempts += 1
                raise urllib.error.URLError("connection lost after send")

            client = T212Client(
                "key", "secret", ledger, opener=fail_once, sleeper=lambda _: None,
                rate_intervals={"/equity/orders/market": 0},
                env="demo", arm_demo_orders=True,
            )
            intent = make_intent_id("daily-open", "AAPL_US_EQ")
            with self.assertRaises(T212Error):
                client.submit_market_order(intent, "AAPL_US_EQ", 1.0, True)
            retry = client.submit_market_order(intent, "AAPL_US_EQ", 1.0, True)
            self.assertEqual(retry["status"], "DUPLICATE_BLOCKED")
            self.assertEqual(attempts, 1)

    def test_quantity_plan_rejects_currency_mismatch(self) -> None:
        from t212_adapter import Target

        target = Target(
            "AAPL_US_EQ", 0.5, 100.0, dt.datetime.now(dt.timezone.utc),
            "EUR", 1.0,
        )
        with self.assertRaisesRegex(T212Error, "quote currency"):
            build_order_plan(
                [target], 1000, [],
                [{"ticker": "AAPL_US_EQ", "currencyCode": "USD"}],
                "GBP",
            )

    def test_quantity_conversion_applies_explicit_fx_rate(self) -> None:
        from t212_adapter import Target

        target = Target(
            "AAPL_US_EQ", 0.5, 100.0, dt.datetime.now(dt.timezone.utc),
            "USD", 0.8,
        )
        plan = build_order_plan(
            [target], 1000, [],
            [{"ticker": "AAPL_US_EQ", "currencyCode": "USD"}],
            "GBP",
        )
        self.assertAlmostEqual(plan[0].quantity, 6.25)
        self.assertAlmostEqual(plan[0].estimated_value, 500.0)

    def test_dry_run_override_prevents_demo_post(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            target_file = Path(directory) / "targets.json"
            write_target(target_file, now)
            ledger = SQLiteLedger(Path(directory) / "state.sqlite3")
            result = execute_targets(
                target_file, ledger, now=now, env="demo", arm_demo_orders=True,
                api_key="key", api_secret="secret", dry_run=True,
            )
            self.assertEqual(result["mode"], "dry_run")
            self.assertEqual(result["orders"][0]["status"], "DRY_RUN")


if __name__ == "__main__":
    unittest.main()
