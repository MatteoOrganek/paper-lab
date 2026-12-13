"""Local-only daily paper ledger.

Run:
    python -m pip install -r requirements.txt
    python paper_ledger.py --signals-file data/signals.csv --prices-file data/prices.csv
    python paper_ledger.py --external-snapshot data/external_positions.json

Inputs are local CSV/JSON files. This module has no broker or network client.
Signals are applied at the supplied date's close; that day's close-to-close P&L
uses the pre-existing holdings. Fees and adverse slippage are charged at fills.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


LOGGER = logging.getLogger("paper_ledger")
EPSILON = 1e-10
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_days (
    date TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    equity REAL NOT NULL,
    invested_value REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    net_pnl REAL NOT NULL,
    net_return REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    turnover REAL NOT NULL,
    active_positions INTEGER NOT NULL,
    signal_count INTEGER NOT NULL,
    sizing_scale REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS targets (
    ticker TEXT PRIMARY KEY,
    target_weight REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    ticker TEXT PRIMARY KEY,
    shares REAL NOT NULL,
    avg_cost REAL NOT NULL,
    target_weight REAL NOT NULL,
    opened_date TEXT NOT NULL,
    holding_days INTEGER NOT NULL,
    last_price REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    signal_ids TEXT NOT NULL,
    action TEXT NOT NULL,
    quantity REAL NOT NULL,
    reference_price REAL NOT NULL,
    fill_price REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    resulting_shares REAL NOT NULL,
    holding_days INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS trades_date_idx ON trades(date DESC, trade_id DESC);
CREATE TABLE IF NOT EXISTS external_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    as_of TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    source_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS external_positions (
    snapshot_id TEXT NOT NULL REFERENCES external_snapshots(snapshot_id),
    ticker TEXT NOT NULL,
    quantity REAL,
    average_price REAL,
    current_price REAL,
    market_value REAL,
    PRIMARY KEY (snapshot_id, ticker)
);
CREATE TABLE IF NOT EXISTS external_fills (
    snapshot_id TEXT NOT NULL REFERENCES external_snapshots(snapshot_id),
    fill_index INTEGER NOT NULL,
    trade_id TEXT,
    ticker TEXT NOT NULL,
    side TEXT,
    quantity REAL,
    price REAL,
    timestamp TEXT,
    PRIMARY KEY (snapshot_id, fill_index)
);
"""


def _read_records(path: Path, collection: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            return [dict(row) for row in csv.DictReader(file)]
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected CSV or JSON input: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        records = value
    elif isinstance(value, dict) and isinstance(value.get(collection), list):
        records = value[collection]
    else:
        raise ValueError(f"{path} must be a list or contain a '{collection}' list.")
    if not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Every record in {path} must be a JSON object.")
    return records


def _required_text(row: dict[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if value is None or not str(value).strip():
        raise ValueError(f"{context}: missing required field '{key}'.")
    return str(value).strip()


def _number(value: Any, label: str, *, optional: bool = False) -> float | None:
    if value is None or str(value).strip() == "":
        if optional:
            return None
        raise ValueError(f"{label} must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


def load_prices(path: Path) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Load unique positive close prices, grouped by ISO date and ticker."""
    records = _read_records(path, "prices")
    prices: dict[str, dict[str, float]] = {}
    for row_number, row in enumerate(records, start=2):
        context = f"{path.name} row {row_number}"
        day = _required_text(row, "date", context)
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError as exc:
            raise ValueError(f"{context}: date must use YYYY-MM-DD.") from exc
        ticker = _required_text(row, "ticker", context).upper()
        close = _number(row.get("close"), f"{context} close")
        assert close is not None
        if close <= 0:
            raise ValueError(f"{context}: close must be greater than zero.")
        if ticker in prices.setdefault(day, {}):
            raise ValueError(f"{context}: duplicate close for {ticker} on {day}.")
        prices[day][ticker] = close
    if not prices:
        raise ValueError(f"No price rows found in {path}.")
    dates = sorted(prices)
    return prices, dates


def load_dividends(path: Path) -> dict[str, dict[str, float]]:
    records = _read_records(path, "prices")
    dividends: dict[str, dict[str, float]] = {}
    for row_number, row in enumerate(records, start=2):
        context = f"{path.name} row {row_number}"
        day = _required_text(row, "date", context)
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError as exc:
            raise ValueError(f"{context}: date must use YYYY-MM-DD.") from exc
        ticker = _required_text(row, "ticker", context).upper()
        dividend = _number(row.get("dividend", 0) or 0, f"{context} dividend")
        assert dividend is not None
        if dividend < 0:
            raise ValueError(f"{context}: dividend must be nonnegative.")
        dividends.setdefault(day, {})[ticker] = dividend
    return dividends


def load_signals(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load lagged explicit long-only targets with required info_date."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    records = _read_records(path, "signals")
    by_day: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str]] = set()
    for row_number, row in enumerate(records, start=2):
        context = f"{path.name} row {row_number}"
        day = _required_text(row, "date", context)
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError as exc:
            raise ValueError(f"{context}: date must use YYYY-MM-DD.") from exc
        info_date_text = _required_text(row, "info_date", context)
        try:
            info_date = dt.date.fromisoformat(info_date_text).isoformat()
        except ValueError as exc:
            raise ValueError(f"{context}: info_date must use YYYY-MM-DD.") from exc
        if info_date >= day:
            raise ValueError(
                f"{context}: info_date must be earlier than date "
                "(signals must use previous-session information)."
            )
        ticker = _required_text(row, "ticker", context).upper()
        key = (day, ticker)
        if key in seen:
            raise ValueError(f"{context}: more than one signal for {ticker} on {day}.")
        seen.add(key)
        action = str(row.get("action") or "").strip().lower()
        weight_value = row.get("target_weight")
        weight = _number(weight_value, f"{context} target_weight", optional=True)
        if weight is not None:
            if not 0 <= weight <= 1:
                raise ValueError(f"{context}: target_weight must be between 0 and 1.")
            if action and action not in ("target", "target_weight"):
                raise ValueError(f"{context}: provide action or target_weight, not both.")
            action = "target"
        elif action not in ("buy", "sell", "flat", "hold"):
            raise ValueError(
                f"{context}: action must be buy, sell, flat, hold, or use target_weight."
            )
        signal_id = str(row.get("signal_id") or f"row-{row_number}").strip()
        by_day.setdefault(day, []).append({
            "ticker": ticker, "action": action, "target_weight": weight,
            "signal_id": signal_id, "info_date": info_date,
        })
    return by_day


def connect_state(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(SCHEMA)
    return connection


@contextmanager
def managed_state(path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect_state(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _metadata(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute(
        "SELECT value FROM metadata WHERE key=?", (key,)
    ).fetchone()
    return str(row["value"]) if row else None


def _initialize_capital(connection: sqlite3.Connection, initial_cash: float) -> None:
    if initial_cash <= 0 or not math.isfinite(initial_cash):
        raise ValueError("Initial cash must be a finite positive amount.")
    saved = _metadata(connection, "initial_cash")
    if saved is None:
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES('initial_cash', ?)",
            (repr(initial_cash),),
        )
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES('cash', ?)",
            (repr(initial_cash),),
        )
    elif not math.isclose(float(saved), initial_cash, rel_tol=0, abs_tol=EPSILON):
        raise ValueError(
            f"State database uses initial cash {saved}; requested {initial_cash}."
        )


def _cash_after_rebalance(
    cash: float,
    current: dict[str, sqlite3.Row],
    target_shares: dict[str, float],
    prices: dict[str, float],
    fee_rate: float,
    slippage_rate: float,
    scale: float,
) -> float:
    result = cash
    for ticker, desired in target_shares.items():
        old_shares = float(current[ticker]["shares"]) if ticker in current else 0.0
        delta = desired * scale - old_shares
        ref_price = prices[ticker]
        fill_price = ref_price * (1 + math.copysign(slippage_rate, delta)) if delta else ref_price
        result -= delta * fill_price
        result -= abs(delta) * ref_price * fee_rate
    return result


def _find_cash_safe_scale(
    cash: float,
    current: dict[str, sqlite3.Row],
    target_shares: dict[str, float],
    prices: dict[str, float],
    fee_rate: float,
    slippage_rate: float,
) -> float:
    if _cash_after_rebalance(
        cash, current, target_shares, prices, fee_rate, slippage_rate, 1.0
    ) >= -EPSILON:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if _cash_after_rebalance(
            cash, current, target_shares, prices, fee_rate, slippage_rate, middle
        ) >= -EPSILON:
            low = middle
        else:
            high = middle
    return low


def run_ledger(
    signals_file: Path,
    prices_file: Path,
    state_db: Path,
    export_dir: Path,
    initial_cash: float = 100_000.0,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    default_weight: float = 0.10,
    cash_ticker: str | None = "BIL",
    start_date: str | None = None,
) -> dict[str, Any]:
    """Apply new dated price rows exactly once and export the local account state."""
    if (
        not math.isfinite(fee_bps) or not math.isfinite(slippage_bps)
        or fee_bps < 0 or slippage_bps < 0
        or fee_bps >= 10_000 or slippage_bps >= 10_000
    ):
        raise ValueError("Fee and slippage bps must be in [0, 10000).")
    if not 0 < default_weight <= 1:
        raise ValueError("Default buy weight must be in (0, 1].")
    prices_by_day, dates = load_prices(prices_file)
    dividends_by_day = load_dividends(prices_file)
    if start_date:
        try:
            parsed_start = dt.date.fromisoformat(start_date).isoformat()
        except ValueError as exc:
            raise ValueError("--start-date must use YYYY-MM-DD.") from exc
        dates = [day for day in dates if day >= parsed_start]
        if not dates:
            raise ValueError(f"No price dates on or after {parsed_start}.")
    if cash_ticker is not None:
        cash_ticker = str(cash_ticker).strip().upper()
        if cash_ticker.lower() == "none":
            cash_ticker = None
    signals_by_day = load_signals(signals_file)
    unknown_signal_dates = sorted(set(signals_by_day) - set(prices_by_day))
    if unknown_signal_dates:
        raise ValueError(
            "Signals must match a date in the price file; unmatched: "
            + ", ".join(unknown_signal_dates[:10])
        )
    fee_rate, slippage_rate = fee_bps / 10_000, slippage_bps / 10_000
    processed = 0
    skipped = 0
    started = time.monotonic()
    with managed_state(state_db) as connection:
        _initialize_capital(connection, initial_cash)
        connection.commit()
        latest = connection.execute("SELECT MAX(date) AS date FROM ledger_days").fetchone()["date"]
        for day_index, day in enumerate(dates):
            if latest and day <= latest:
                skipped += 1
                continue
            day_prices = prices_by_day[day]
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute(
                    "SELECT 1 FROM ledger_days WHERE date=?", (day,)
                ).fetchone():
                    skipped += 1
                    latest = day
                    continue
                cash = float(_metadata(connection, "cash") or initial_cash)
                prior_cash = cash
                if cash_ticker and day_index > 0:
                    previous_day = dates[day_index - 1]
                    previous_close = prices_by_day[previous_day].get(cash_ticker)
                    current_close = day_prices.get(cash_ticker)
                    if previous_close is not None and current_close is not None:
                        cash *= (
                            current_close + dividends_by_day.get(day, {}).get(cash_ticker, 0.0)
                        ) / previous_close
                position_rows = connection.execute(
                    "SELECT * FROM positions ORDER BY ticker"
                ).fetchall()
                positions = {str(row["ticker"]): row for row in position_rows}
                prior_invested = sum(
                    float(row["shares"]) * float(row["last_price"])
                    for row in position_rows
                )
                prior_equity = prior_cash + prior_invested
                missing = sorted(set(positions) - set(day_prices))
                if missing:
                    raise ValueError(
                        f"Missing close prices on {day} for open positions: "
                        + ", ".join(missing)
                    )

                gross_pnl = 0.0
                dividend_income = sum(
                    float(row["shares"]) * dividends_by_day.get(day, {}).get(ticker, 0.0)
                    for ticker, row in positions.items()
                )
                cash += dividend_income
                gross_pnl += dividend_income
                for ticker, row in positions.items():
                    price = day_prices[ticker]
                    gross_pnl += float(row["shares"]) * (
                        price - float(row["last_price"])
                    )
                    connection.execute(
                        "UPDATE positions SET last_price=?, holding_days=holding_days+1 "
                        "WHERE ticker=?", (price, ticker),
                    )
                pretrade_equity = cash + sum(
                    float(row["shares"]) * day_prices[ticker]
                    for ticker, row in positions.items()
                )
                if pretrade_equity <= 0:
                    raise ValueError(f"Portfolio equity is nonpositive on {day}.")

                todays_signals = signals_by_day.get(day, [])
                signal_ids: list[str] = []
                should_rebalance = False
                for signal in todays_signals:
                    ticker = signal["ticker"]
                    if ticker not in day_prices:
                        raise ValueError(f"No close for signal ticker {ticker} on {day}.")
                    signal_ids.append(signal["signal_id"])
                    action = signal["action"]
                    if action == "hold":
                        continue
                    should_rebalance = True
                    if action == "target":
                        weight = float(signal["target_weight"])
                    elif action == "buy":
                        weight = default_weight
                    else:
                        weight = 0.0
                    connection.execute(
                        "INSERT INTO targets(ticker, target_weight) VALUES(?, ?) "
                        "ON CONFLICT(ticker) DO UPDATE SET target_weight=excluded.target_weight",
                        (ticker, weight),
                    )
                targets = {
                    str(row["ticker"]): float(row["target_weight"])
                    for row in connection.execute("SELECT ticker, target_weight FROM targets")
                }
                target_sum = sum(targets.values())
                if target_sum > 1 + EPSILON:
                    raise ValueError(
                        f"Target weights sum to {target_sum:.6f} after {day}; "
                        "long-only targets may not exceed 1."
                    )

                fees = 0.0
                slippage_cost = 0.0
                daily_realized = 0.0
                turnover_notional = 0.0
                sizing_scale = 1.0
                if should_rebalance:
                    all_tickers = set(positions) | {
                        ticker for ticker, weight in targets.items()
                        if weight > EPSILON
                    }
                    missing = sorted(all_tickers - set(day_prices))
                    if missing:
                        raise ValueError(
                            f"Missing close prices on {day} for rebalance tickers: "
                            + ", ".join(missing)
                        )
                    desired = {
                        ticker: targets.get(ticker, 0.0) * pretrade_equity
                        / day_prices[ticker]
                        for ticker in all_tickers
                    }
                    sizing_scale = _find_cash_safe_scale(
                        cash, positions, desired, day_prices, fee_rate, slippage_rate
                    )
                    for ticker in sorted(all_tickers):
                        old_row = positions.get(ticker)
                        old_shares = float(old_row["shares"]) if old_row else 0.0
                        old_cost = float(old_row["avg_cost"]) if old_row else 0.0
                        old_days = int(old_row["holding_days"]) + 1 if old_row else 0
                        old_opened = str(old_row["opened_date"]) if old_row else day
                        new_shares = desired[ticker] * sizing_scale
                        delta = new_shares - old_shares
                        if abs(delta) <= EPSILON:
                            continue
                        ref_price = day_prices[ticker]
                        fill_price = ref_price * (
                            1 + math.copysign(slippage_rate, delta)
                        )
                        notional = abs(delta) * ref_price
                        fee = notional * fee_rate
                        slippage = notional * slippage_rate
                        realized = (
                            min(-delta, old_shares) * (fill_price - old_cost)
                            if delta < 0 and old_shares > 0 else 0.0
                        )
                        daily_realized += realized
                        fees += fee
                        slippage_cost += slippage
                        turnover_notional += notional
                        cash -= delta * fill_price + fee
                        source_ids = json.dumps(signal_ids, separators=(",", ":"))
                        action_name = "BUY" if delta > 0 else "SELL"
                        holding_days = old_days if old_shares > EPSILON else 0
                        connection.execute(
                            "INSERT INTO trades(date,ticker,signal_ids,action,quantity,"
                            "reference_price,fill_price,notional,fee,slippage_cost,"
                            "realized_pnl,resulting_shares,holding_days) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (day, ticker, source_ids, action_name, delta, ref_price,
                             fill_price, notional, fee, slippage, realized,
                             max(0.0, new_shares), holding_days),
                        )
                        if new_shares <= EPSILON:
                            connection.execute("DELETE FROM positions WHERE ticker=?", (ticker,))
                            positions.pop(ticker, None)
                        else:
                            if delta > 0:
                                avg_cost = (
                                    old_shares * old_cost + delta * fill_price
                                ) / new_shares
                                opened_date = old_opened if old_shares > EPSILON else day
                                holding_days = old_days if old_shares > EPSILON else 1
                            else:
                                avg_cost = old_cost
                                opened_date = old_opened
                                holding_days = old_days
                            connection.execute(
                                "INSERT INTO positions(ticker,shares,avg_cost,target_weight,"
                                "opened_date,holding_days,last_price) VALUES(?,?,?,?,?,?,?) "
                                "ON CONFLICT(ticker) DO UPDATE SET shares=excluded.shares,"
                                "avg_cost=excluded.avg_cost,target_weight=excluded.target_weight,"
                                "opened_date=excluded.opened_date,"
                                "holding_days=excluded.holding_days,last_price=excluded.last_price",
                                (ticker, new_shares, avg_cost, targets.get(ticker, 0.0),
                                 opened_date, holding_days, ref_price),
                            )
                            positions[ticker] = connection.execute(
                                "SELECT * FROM positions WHERE ticker=?", (ticker,)
                            ).fetchone()

                if cash < -1e-6:
                    raise ArithmeticError(
                        f"Cash became negative ({cash:.8f}) on {day}; refusing invalid ledger."
                    )
                cash = max(0.0, cash)
                invested = sum(
                    float(row["shares"]) * day_prices[ticker]
                    for ticker, row in positions.items()
                )
                equity = cash + invested
                net_pnl = equity - prior_equity
                net_return = net_pnl / prior_equity if prior_equity > 0 else 0.0
                unrealized = sum(
                    float(row["shares"])
                    * (day_prices[ticker] - float(row["avg_cost"]))
                    for ticker, row in positions.items()
                )
                connection.execute(
                    "INSERT INTO ledger_days(date,cash,equity,invested_value,gross_pnl,"
                    "net_pnl,net_return,realized_pnl,unrealized_pnl,fees,slippage_cost,"
                    "turnover,active_positions,signal_count,sizing_scale) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (day, cash, equity, invested, gross_pnl, net_pnl, net_return,
                     daily_realized, unrealized, fees, slippage_cost,
                     turnover_notional / max(prior_equity, EPSILON),
                     len(positions), len(todays_signals), sizing_scale),
                )
                connection.execute(
                    "INSERT INTO metadata(key,value) VALUES('cash',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (repr(cash),),
                )
            latest = day
            processed += 1
    export_state(state_db, export_dir)
    result = {
        "processed_days": processed,
        "skipped_days": skipped,
        "last_date": latest,
        "database": str(state_db),
        "exports": str(export_dir),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    LOGGER.info(
        "Ledger processed %d day(s), skipped %d existing day(s); latest=%s (%.3fs).",
        processed, skipped, latest or "none", result["elapsed_seconds"],
    )
    return result


def import_external_snapshot(snapshot_file: Path, state_db: Path) -> str:
    """Persist allowlisted external snapshot fields without changing the paper book."""
    if not snapshot_file.is_file():
        raise FileNotFoundError(f"Snapshot file does not exist: {snapshot_file}")
    payload = json.loads(snapshot_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("External snapshot must be a JSON object.")
    as_of = str(payload.get("as_of") or dt.datetime.now(dt.timezone.utc).isoformat())
    raw_positions = payload.get("positions", [])
    if isinstance(raw_positions, dict):
        normalized_positions = [
            {"ticker": ticker, **(value if isinstance(value, dict) else {"quantity": value})}
            for ticker, value in raw_positions.items()
        ]
    elif isinstance(raw_positions, list):
        normalized_positions = raw_positions
    else:
        raise ValueError("Snapshot 'positions' must be a list or object.")
    raw_fills = payload.get("fills", [])
    if not isinstance(raw_fills, list) or not all(isinstance(x, dict) for x in raw_fills):
        raise ValueError("Snapshot 'fills' must be a list of objects.")
    snapshot_id = uuid.uuid4().hex
    with managed_state(state_db) as connection:
        connection.execute(
            "INSERT INTO external_snapshots(snapshot_id,as_of,imported_at,source_name) "
            "VALUES(?,?,?,?)",
            (snapshot_id, as_of, dt.datetime.now(dt.timezone.utc).isoformat(),
             snapshot_file.name),
        )
        for row in normalized_positions:
            if not isinstance(row, dict):
                raise ValueError("Every external position must be an object.")
            ticker = _required_text(
                {"ticker": row.get("ticker", row.get("symbol"))}, "ticker", "position"
            ).upper()
            connection.execute(
                "INSERT INTO external_positions VALUES(?,?,?,?,?,?)",
                (snapshot_id, ticker,
                 _number(row.get("quantity", row.get("shares")), "quantity", optional=True),
                 _number(row.get("average_price"), "average_price", optional=True),
                 _number(row.get("current_price"), "current_price", optional=True),
                 _number(row.get("market_value"), "market_value", optional=True)),
            )
        for index, row in enumerate(raw_fills):
            ticker = _required_text(
                {"ticker": row.get("ticker", row.get("symbol"))}, "ticker", "fill"
            ).upper()
            connection.execute(
                "INSERT INTO external_fills VALUES(?,?,?,?,?,?,?,?)",
                (snapshot_id, index, str(row.get("trade_id") or "") or None, ticker,
                 str(row.get("side") or "") or None,
                 _number(row.get("quantity", row.get("shares")), "fill quantity", optional=True),
                 _number(row.get("price"), "fill price", optional=True),
                 str(row.get("timestamp") or "") or None),
            )
    LOGGER.info(
        "Imported external snapshot %s (%d positions, %d fills); paper positions unchanged.",
        snapshot_file.name, len(normalized_positions), len(raw_fills),
    )
    return snapshot_id


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_state(state_db: Path, export_dir: Path) -> dict[str, str]:
    """Write stable CSV/JSON views of paper and imported external state."""
    export_dir.mkdir(parents=True, exist_ok=True)
    with managed_state(state_db) as connection:
        daily = [dict(row) for row in connection.execute(
            "SELECT * FROM ledger_days ORDER BY date"
        )]
        positions = [dict(row) for row in connection.execute(
            "SELECT * FROM positions ORDER BY ticker"
        )]
        trades = [dict(row) for row in connection.execute(
            "SELECT * FROM trades ORDER BY date, trade_id"
        )]
        external_positions = [dict(row) for row in connection.execute(
            "SELECT p.*,s.as_of,s.source_name FROM external_positions p "
            "JOIN external_snapshots s USING(snapshot_id) ORDER BY s.imported_at,p.ticker"
        )]
        external_fills = [dict(row) for row in connection.execute(
            "SELECT f.*,s.as_of,s.source_name FROM external_fills f "
            "JOIN external_snapshots s USING(snapshot_id) ORDER BY s.imported_at,f.fill_index"
        )]
        account = {
            "initial_cash": float(_metadata(connection, "initial_cash") or 0),
            "cash": float(_metadata(connection, "cash") or 0),
            "last_date": daily[-1]["date"] if daily else None,
            "equity": daily[-1]["equity"] if daily else float(
                _metadata(connection, "initial_cash") or 0
            ),
            "realized_pnl_total": sum(float(row["realized_pnl"]) for row in daily),
            "latest_snapshot_as_of": (
                connection.execute(
                    "SELECT as_of FROM external_snapshots ORDER BY imported_at DESC LIMIT 1"
                ).fetchone() or {"as_of": None}
            )["as_of"],
        }
    _write_csv(
        export_dir / "equity_curve.csv", daily,
        ["date", "cash", "equity", "invested_value", "gross_pnl", "net_pnl",
         "net_return", "realized_pnl", "unrealized_pnl", "fees", "slippage_cost",
         "turnover", "active_positions", "signal_count", "sizing_scale"],
    )
    _write_csv(
        export_dir / "positions.csv", positions,
        ["ticker", "shares", "avg_cost", "target_weight", "opened_date",
         "holding_days", "last_price"],
    )
    _write_csv(
        export_dir / "trades.csv", trades,
        ["trade_id", "date", "ticker", "signal_ids", "action", "quantity",
         "reference_price", "fill_price", "notional", "fee", "slippage_cost",
         "realized_pnl", "resulting_shares", "holding_days"],
    )
    _write_csv(
        export_dir / "external_positions.csv", external_positions,
        ["snapshot_id", "as_of", "source_name", "ticker", "quantity",
         "average_price", "current_price", "market_value"],
    )
    _write_csv(
        export_dir / "external_fills.csv", external_fills,
        ["snapshot_id", "as_of", "source_name", "fill_index", "trade_id",
         "ticker", "side", "quantity", "price", "timestamp"],
    )
    (export_dir / "account.json").write_text(
        json.dumps(account, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "equity_curve": str(export_dir / "equity_curve.csv"),
        "positions": str(export_dir / "positions.csv"),
        "trades": str(export_dir / "trades.csv"),
        "account": str(export_dir / "account.json"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate daily paper fills from local signal and price files."
    )
    parser.add_argument("--signals-file", default=str(DATA_DIR / "signals.csv"))
    parser.add_argument("--prices-file", default=str(DATA_DIR / "prices.csv"))
    parser.add_argument("--state-db", default=str(DATA_DIR / "paper_state.sqlite"))
    parser.add_argument("--export-dir", default=str(DATA_DIR / "exports"))
    parser.add_argument("--external-snapshot")
    parser.add_argument(
        "--import-only", action="store_true",
        help="Import --external-snapshot and export it without processing signals.",
    )
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=4.0)
    parser.add_argument("--default-weight", type=float, default=0.10)
    parser.add_argument("--cash-ticker", default="BIL",
                        help="Ticker used for uninvested cash, or 'none'.")
    parser.add_argument("--start-date", help="Ignore earlier price dates; initial cash starts here.")
    parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")
    args = parser.parse_args(argv)
    if args.fee_bps < 0 or args.slippage_bps < 0:
        parser.error("--fee-bps and --slippage-bps must be nonnegative.")
    if args.initial_cash <= 0:
        parser.error("--initial-cash must be positive.")
    if not 0 < args.default_weight <= 1:
        parser.error("--default-weight must be in (0, 1].")
    if args.import_only and not args.external_snapshot:
        parser.error("--import-only requires --external-snapshot.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        if args.external_snapshot:
            import_external_snapshot(
                Path(args.external_snapshot), Path(args.state_db)
            )
        if args.import_only:
            export_state(Path(args.state_db), Path(args.export_dir))
            return 0
        if Path(args.signals_file).is_file() and Path(args.prices_file).is_file():
            result = run_ledger(
                Path(args.signals_file), Path(args.prices_file), Path(args.state_db),
                Path(args.export_dir), args.initial_cash, args.fee_bps,
                args.slippage_bps, args.default_weight, args.cash_ticker,
                args.start_date,
            )
            print(json.dumps(result, indent=2))
        elif not args.external_snapshot:
            raise FileNotFoundError(
                "Provide both --signals-file and --prices-file, or use "
                "--external-snapshot to import a snapshot."
            )
        else:
            export_state(Path(args.state_db), Path(args.export_dir))
        return 0
    except (OSError, ValueError, sqlite3.Error, ArithmeticError) as exc:
        LOGGER.error("Paper ledger failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
