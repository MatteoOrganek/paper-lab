import csv
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from paper_ledger import import_external_snapshot, run_ledger


class PaperLedgerTests(unittest.TestCase):
    def _write_csv(
        self, path: Path, columns: list[str], rows: list[dict[str, object]]
    ) -> None:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_fill_pnl_costs_holding_period_and_restart_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            db = root / "paper.sqlite"
            exports = root / "exports"
            self._write_csv(prices, ["date", "ticker", "close"], [
                {"date": "2024-01-02", "ticker": "AAA", "close": 100},
                {"date": "2024-01-03", "ticker": "AAA", "close": 110},
                {"date": "2024-01-04", "ticker": "AAA", "close": 120},
            ])
            self._write_csv(
                signals, ["date", "info_date", "ticker", "signal_id", "action", "target_weight"], [
                    {"date": "2024-01-02", "info_date": "2024-01-01", "ticker": "AAA",
                     "signal_id": "entry", "action": "", "target_weight": 0.5},
                    {"date": "2024-01-04", "info_date": "2024-01-03", "ticker": "AAA",
                     "signal_id": "exit", "action": "sell", "target_weight": ""},
                ],
            )
            result = run_ledger(
                signals, prices, db, exports, initial_cash=1000,
                fee_bps=10, slippage_bps=20,
            )
            self.assertEqual(result["processed_days"], 3)
            with closing(sqlite3.connect(db)) as connection:
                days = connection.execute(
                    "SELECT date,equity,gross_pnl,net_pnl,fees,slippage_cost,"
                    "realized_pnl FROM ledger_days ORDER BY date"
                ).fetchall()
                trades = connection.execute(
                    "SELECT action,quantity,fill_price,fee,slippage_cost,"
                    "realized_pnl,holding_days FROM trades ORDER BY trade_id"
                ).fetchall()
                open_positions = connection.execute(
                    "SELECT COUNT(*) FROM positions"
                ).fetchone()[0]
            self.assertAlmostEqual(days[0][1], 998.5)
            self.assertAlmostEqual(days[0][2], 0.0)
            self.assertAlmostEqual(days[0][3], -1.5)
            self.assertAlmostEqual(days[0][4], 0.5)
            self.assertAlmostEqual(days[0][5], 1.0)
            self.assertAlmostEqual(days[1][2], 50.0)
            self.assertAlmostEqual(days[1][3], 50.0)
            self.assertEqual([trade[0] for trade in trades], ["BUY", "SELL"])
            self.assertAlmostEqual(trades[0][1], 5.0)
            self.assertAlmostEqual(trades[0][2], 100.2)
            self.assertAlmostEqual(trades[1][2], 119.76)
            self.assertAlmostEqual(trades[1][5], 97.8)
            self.assertGreaterEqual(trades[1][6], 2)
            self.assertEqual(open_positions, 0)
            self.assertTrue((exports / "equity_curve.csv").is_file())
            repeated = run_ledger(
                signals, prices, db, exports, initial_cash=1000,
                fee_bps=10, slippage_bps=20,
            )
            self.assertEqual(repeated["processed_days"], 0)
            self.assertEqual(repeated["skipped_days"], 3)
            with closing(sqlite3.connect(db)) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM trades").fetchone()[0], 2)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM ledger_days").fetchone()[0], 3)

    def test_cash_ticker_close_to_close_return_is_applied(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            self._write_csv(prices, ["date", "ticker", "close"], [
                {"date": "2024-01-02", "ticker": "BIL", "close": 100},
                {"date": "2024-01-03", "ticker": "BIL", "close": 101},
            ])
            self._write_csv(signals, ["date", "info_date", "ticker", "target_weight"], [])
            run_ledger(signals, prices, root / "paper.sqlite", root / "exports",
                       initial_cash=1000, cash_ticker="BIL")
            with closing(sqlite3.connect(root / "paper.sqlite")) as connection:
                values = connection.execute(
                    "SELECT equity,net_pnl FROM ledger_days ORDER BY date"
                ).fetchall()
            self.assertAlmostEqual(values[1][0], 1010)
            self.assertAlmostEqual(values[1][1], 10)

    def test_start_date_resets_initial_cash_at_first_included_day(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            self._write_csv(prices, ["date", "ticker", "close"], [
                {"date": "2024-01-02", "ticker": "BIL", "close": 100},
                {"date": "2024-01-03", "ticker": "BIL", "close": 110},
            ])
            self._write_csv(signals, ["date", "info_date", "ticker", "target_weight"], [])
            result = run_ledger(
                signals, prices, root / "paper.sqlite", root / "exports",
                initial_cash=1000, cash_ticker="BIL", start_date="2024-01-03",
            )
            self.assertEqual(result["processed_days"], 1)
            with closing(sqlite3.connect(root / "paper.sqlite")) as connection:
                row = connection.execute("SELECT date,equity FROM ledger_days").fetchone()
            self.assertEqual(row, ("2024-01-03", 1000.0))

    def test_ex_dividend_cash_credit_increases_equity_by_shares_times_dividend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            self._write_csv(prices, ["date", "ticker", "close", "adj_close", "dividend"], [
                {"date": "2024-01-02", "ticker": "AAA", "close": 100, "adj_close": 100, "dividend": 0},
                {"date": "2024-01-03", "ticker": "AAA", "close": 100, "adj_close": 100, "dividend": 1},
            ])
            self._write_csv(signals, ["date", "info_date", "ticker", "target_weight"], [
                {"date": "2024-01-02", "info_date": "2024-01-01", "ticker": "AAA", "target_weight": 0.5},
            ])
            run_ledger(
                signals, prices, root / "paper.sqlite", root / "exports",
                initial_cash=1000, fee_bps=0, slippage_bps=0, cash_ticker="none",
            )
            with closing(sqlite3.connect(root / "paper.sqlite")) as connection:
                equity = connection.execute(
                    "SELECT equity FROM ledger_days ORDER BY date"
                ).fetchall()
                shares = connection.execute("SELECT shares FROM positions").fetchone()[0]
            self.assertAlmostEqual(equity[1][0] - equity[0][0], shares * 1.0)

    def test_info_date_is_required_and_must_precede_fill_date(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            self._write_csv(prices, ["date", "ticker", "close"], [
                {"date": "2024-01-02", "ticker": "AAA", "close": 10},
            ])
            self._write_csv(signals, ["date", "info_date", "ticker", "target_weight"], [
                {"date": "2024-01-02", "info_date": "2024-01-02", "ticker": "AAA", "target_weight": 0.5},
            ])
            with self.assertRaisesRegex(ValueError, "info_date"):
                run_ledger(signals, prices, root / "paper.sqlite", root / "exports")

    def test_external_snapshot_is_reporting_only_and_allowlisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "paper.sqlite"
            snapshot = root / "external_positions.json"
            snapshot.write_text(json.dumps({
                "as_of": "2024-01-03T20:00:00Z",
                "access_token": "must-not-be-persisted",
                "positions": {
                    "AAA": {"quantity": 3, "average_price": 10, "market_value": 33},
                },
                "fills": [{
                    "trade_id": "f1", "ticker": "AAA", "side": "BUY",
                    "quantity": 3, "price": 10, "timestamp": "2024-01-03T10:00:00Z",
                }],
            }), encoding="utf-8")
            import_external_snapshot(snapshot, db)
            with closing(sqlite3.connect(db)) as connection:
                rows = connection.execute(
                    "SELECT ticker,quantity,average_price,market_value "
                    "FROM external_positions"
                ).fetchall()
                metadata = connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='external_snapshots'"
                ).fetchone()
                paper_positions = connection.execute(
                    "SELECT COUNT(*) FROM positions"
                ).fetchone()[0]
            self.assertEqual(rows, [("AAA", 3.0, 10.0, 33.0)])
            self.assertIsNotNone(metadata)
            self.assertEqual(paper_positions, 0)
            self.assertNotIn("must-not-be-persisted", db.read_bytes().decode("latin1"))

    def test_long_only_target_weights_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = root / "prices.csv"
            signals = root / "signals.csv"
            self._write_csv(prices, ["date", "ticker", "close"], [
                {"date": "2024-01-02", "ticker": "AAA", "close": 10},
                {"date": "2024-01-02", "ticker": "BBB", "close": 10},
            ])
            self._write_csv(
                signals, ["date", "info_date", "ticker", "target_weight"], [
                    {"date": "2024-01-02", "info_date": "2024-01-01", "ticker": "AAA", "target_weight": 0.7},
                    {"date": "2024-01-02", "info_date": "2024-01-01", "ticker": "BBB", "target_weight": 0.4},
                ],
            )
            with self.assertRaisesRegex(ValueError, "sum to"):
                run_ledger(
                    signals, prices, root / "paper.sqlite", root / "exports",
                    initial_cash=1000,
                )


if __name__ == "__main__":
    unittest.main()
