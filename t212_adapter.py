"""Trading 212 official Demo v0 adapter.

Never targets the live API. Order POSTs require all of:
    --env demo, --arm-demo-orders, T212_API_KEY and T212_API_SECRET.

Dry-run mode makes no HTTP requests. It uses the target file's
``dry_run_snapshot`` to calculate and log intended orders.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import logging
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generator


DEMO_API_ROOT = "https://demo.trading212.com/api/v0"
LOGGER = logging.getLogger("t212_adapter")
RATE_INTERVALS = {
    "/equity/account/summary": 5.0,
    "/equity/positions": 1.0,
    "/equity/metadata/instruments": 50.0,
    "/equity/orders/market": 1.2,
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, _req: Any, _fp: Any, _code: int, _msg: str,
                         _headers: Any, _newurl: str) -> None:
        del _req, _fp, _code, _msg, _headers, _newurl
        return None


def _open_demo_url(request: urllib.request.Request, timeout: int) -> Any:
    opener = urllib.request.build_opener(_NoRedirect())
    return opener.open(request, timeout=timeout)


class T212Error(RuntimeError):
    """Base error for API, input, and safety failures."""


class T212HTTPError(T212Error):
    """An API request failed with an HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(f"Trading 212 returned HTTP {status}: {message}")
        self.status = status


@dataclass(frozen=True)
class Target:
    ticker: str
    weight: float
    reference_price: float
    price_as_of: dt.datetime
    price_currency: str = ""
    fx_to_account: float = 1.0


@dataclass(frozen=True)
class OrderIntent:
    ticker: str
    quantity: float
    estimated_value: float
    reason: str


def parse_timestamp(value: Any, field: str) -> dt.datetime:
    if not isinstance(value, str) or not value.strip():
        raise T212Error(f"{field} must be an ISO-8601 timestamp with timezone.")
    try:
        parsed = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise T212Error(f"Invalid {field}: expected ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise T212Error(f"{field} must include a timezone.")
    return parsed.astimezone(dt.timezone.utc)


def load_targets(path: Path, now: dt.datetime, max_age_hours: float) -> tuple[
    list[Target], dict[str, Any]
]:
    if not math.isfinite(max_age_hours) or max_age_hours <= 0:
        raise T212Error("Maximum target age must be positive and finite.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise T212Error(f"Cannot read target file {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("targets"), list):
        raise T212Error("Target file must be an object with a 'targets' list.")
    as_of = parse_timestamp(payload.get("as_of"), "as_of")
    age = (now.astimezone(dt.timezone.utc) - as_of).total_seconds()
    if age < -60:
        raise T212Error("Target file as_of timestamp is in the future.")
    if age > max_age_hours * 3600:
        raise T212Error(
            f"Target file is stale ({age / 3600:.1f}h; max {max_age_hours:.1f}h)."
        )
    targets: list[Target] = []
    seen: set[str] = set()
    for row in payload["targets"]:
        if not isinstance(row, dict):
            raise T212Error("Each target must be an object.")
        ticker = str(row.get("ticker", "")).strip()
        if not ticker or ticker in seen:
            raise T212Error(f"Target ticker is missing or duplicated: {ticker!r}.")
        seen.add(ticker)
        try:
            weight = float(row["weight"])
            price = float(row["reference_price"])
            fx_to_account = float(row["fx_to_account"])
        except (KeyError, TypeError, ValueError) as exc:
            raise T212Error(
                f"{ticker}: weight, reference_price, and fx_to_account are required numbers."
            ) from exc
        price_currency = str(row.get("price_currency", "")).strip().upper()
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise T212Error(f"{ticker}: target weight must be between 0 and 1.")
        if not math.isfinite(price) or price <= 0:
            raise T212Error(f"{ticker}: reference_price must be positive and finite.")
        if not price_currency:
            raise T212Error(f"{ticker}: price_currency is required.")
        if not math.isfinite(fx_to_account) or fx_to_account <= 0:
            raise T212Error(f"{ticker}: fx_to_account must be positive and finite.")
        price_as_of = parse_timestamp(row.get("price_as_of"), f"{ticker}.price_as_of")
        price_age = (now.astimezone(dt.timezone.utc) - price_as_of).total_seconds()
        if price_age < -60 or price_age > max_age_hours * 3600:
            raise T212Error(f"{ticker}: reference price is future-dated or stale.")
        if price_as_of > as_of + dt.timedelta(minutes=1):
            raise T212Error(f"{ticker}: price timestamp is later than target as_of.")
        targets.append(Target(
            ticker, weight, price, price_as_of, price_currency, fx_to_account
        ))
    if not targets:
        raise T212Error(
            "targets must list at least one instrument; use explicit zero-weight "
            "entries for an all-cash target."
        )
    if sum(target.weight for target in targets) > 1.000001:
        raise T212Error("Long-only target weights must sum to at most 1.")
    preview = payload.get("dry_run_snapshot", {})
    if not isinstance(preview, dict):
        raise T212Error("dry_run_snapshot must be an object.")
    return targets, preview


class SQLiteLedger:
    """Persistent rate limiter, response cache, and non-idempotent order ledger."""

    def __init__(self, path: Path):
        self.initialize(path, readonly=False)

    @classmethod
    def read_only(cls, path: Path) -> "SQLiteLedger":
        instance = cls.__new__(cls)
        instance.initialize(path, readonly=True)
        return instance

    def initialize(self, path: Path, readonly: bool) -> None:
        self.path = path.resolve()
        self.readonly = readonly
        if readonly:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.session() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS order_intents (
                    intent_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    status TEXT NOT NULL,
                    response_json TEXT,
                    error_text TEXT
                );
                CREATE TABLE IF NOT EXISTS rate_slots (
                    endpoint TEXT PRIMARY KEY,
                    next_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    fetched_at REAL NOT NULL,
                    body_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS account_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    captured_at TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    positions_json TEXT NOT NULL
                );
                """
            )

    def connect(self) -> sqlite3.Connection:
        if self.readonly:
            uri = self.path.as_uri() + "?mode=ro"
            db = sqlite3.connect(uri, timeout=30, uri=True)
        else:
            db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def session(self) -> Generator[sqlite3.Connection, None, None]:
        db = self.connect()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def wait_for_rate_slot(
        self,
        endpoint: str,
        interval: float,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        with self.session() as db:
            db.execute("BEGIN IMMEDIATE")
            now = clock()
            row = db.execute(
                "SELECT next_at FROM rate_slots WHERE endpoint=?", (endpoint,)
            ).fetchone()
            scheduled = max(now, float(row["next_at"]) if row else now)
            db.execute(
                """INSERT INTO rate_slots(endpoint,next_at) VALUES(?,?)
                   ON CONFLICT(endpoint) DO UPDATE SET next_at=excluded.next_at""",
                (endpoint, scheduled + interval),
            )
        delay = scheduled - clock()
        if delay > 0:
            sleeper(delay)

    def cached(self, key: str, max_age: float, now: float) -> Any | None:
        with self.session() as db:
            row = db.execute(
                "SELECT fetched_at, body_json FROM api_cache WHERE cache_key=?",
                (key,),
            ).fetchone()
        if row and now - float(row["fetched_at"]) <= max_age:
            return json.loads(row["body_json"])
        return None

    def cache(self, key: str, body: Any, now: float) -> None:
        with self.session() as db:
            db.execute(
                """INSERT OR REPLACE INTO api_cache(cache_key,fetched_at,body_json)
                   VALUES(?,?,?)""",
                (key, now, json.dumps(body, separators=(",", ":"))),
            )

    def claim_order(self, intent_id: str, ticker: str, quantity: float) -> bool:
        with self.session() as db:
            existing = db.execute(
                "SELECT status FROM order_intents WHERE intent_id=?", (intent_id,)
            ).fetchone()
            if existing is None:
                db.execute(
                    """INSERT INTO order_intents
                       (intent_id,created_at,ticker,quantity,status)
                       VALUES(?,?,?,?,?)""",
                    (
                        intent_id,
                        dt.datetime.now(dt.timezone.utc).isoformat(),
                        ticker,
                        quantity,
                        "PENDING",
                    ),
                )
                return True
            if existing["status"] != "DRY_RUN":
                return False
            db.execute(
                """UPDATE order_intents SET created_at=?,ticker=?,quantity=?,
                   status='PENDING',response_json=NULL,error_text=NULL
                   WHERE intent_id=? AND status='DRY_RUN'""",
                (
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    ticker,
                    quantity,
                    intent_id,
                ),
            )
            return db.total_changes > 0

    def record_dry_run(
        self, intent_id: str, ticker: str, quantity: float, estimated_value: float
    ) -> None:
        detail = json.dumps({"estimated_value": estimated_value})
        with self.session() as db:
            db.execute(
                """INSERT INTO order_intents
                   (intent_id,created_at,ticker,quantity,status,response_json)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(intent_id) DO UPDATE SET
                   created_at=excluded.created_at,ticker=excluded.ticker,
                   quantity=excluded.quantity,status='DRY_RUN',
                   response_json=excluded.response_json,error_text=NULL
                   WHERE order_intents.status='DRY_RUN'""",
                (
                    intent_id,
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    ticker,
                    quantity,
                    "DRY_RUN",
                    detail,
                ),
            )

    def finish_order(
        self,
        intent_id: str,
        status: str,
        response: Any = None,
        error: str | None = None,
    ) -> None:
        with self.session() as db:
            db.execute(
                """UPDATE order_intents SET status=?, response_json=?, error_text=?
                   WHERE intent_id=?""",
                (
                    status,
                    json.dumps(response) if response is not None else None,
                    error,
                    intent_id,
                ),
            )

    def save_snapshot(
        self, summary: dict[str, Any], positions: list[dict[str, Any]]
    ) -> None:
        with self.session() as db:
            db.execute(
                """INSERT INTO account_snapshots(captured_at,summary_json,positions_json)
                   VALUES(?,?,?)""",
                (
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    json.dumps(summary),
                    json.dumps(positions),
                ),
            )

    def recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.session() as db:
            rows = db.execute(
                """SELECT intent_id,created_at,ticker,quantity,status,
                          response_json,error_text
                   FROM order_intents ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["response"] = (
                json.loads(item.pop("response_json"))
                if item.get("response_json") else None
            )
            results.append(item)
        return results

    def snapshots(self, limit: int = 1000) -> list[dict[str, Any]]:
        with self.session() as db:
            rows = db.execute(
                """SELECT captured_at,summary_json,positions_json
                   FROM account_snapshots ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        rows = list(reversed(rows))
        return [{
            "captured_at": row["captured_at"],
            "summary": json.loads(row["summary_json"]),
            "positions": json.loads(row["positions_json"]),
        } for row in rows]


class T212Client:
    """Minimal client pinned to the official Trading 212 Demo API."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        ledger: SQLiteLedger,
        opener: Callable[..., Any] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        rate_intervals: dict[str, float] | None = None,
        env: str | None = None,
        arm_demo_orders: bool = False,
        dry_run: bool = False,
    ):
        if env not in (None, "demo"):
            raise T212Error("Only the Trading 212 Demo environment is supported.")
        if not api_key or not api_secret:
            raise T212Error("T212_API_KEY and T212_API_SECRET are both required.")
        self._authorization = "Basic " + base64.b64encode(
            f"{api_key}:{api_secret}".encode("utf-8")
        ).decode("ascii")
        self.ledger = ledger
        self.opener = opener or _open_demo_url
        self.sleeper = sleeper
        self.clock = clock
        self.rate_intervals = rate_intervals or RATE_INTERVALS
        self.allow_order_posts = env == "demo" and arm_demo_orders and not dry_run

    def request(self, method: str, endpoint: str, body: Any = None) -> Any:
        if method.upper() == "POST":
            if endpoint != "/equity/orders/market":
                raise T212Error(f"Unsupported POST endpoint: {endpoint}")
            if not self.allow_order_posts:
                raise T212Error(
                    "Order POST blocked: explicit Demo environment and arming "
                    "are both required."
                )
        interval = self.rate_intervals.get(endpoint, 1.0)
        self.ledger.wait_for_rate_slot(endpoint, interval, self.clock, self.sleeper)
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            DEMO_API_ROOT + endpoint,
            data=data,
            method=method,
            headers={
                "Authorization": self._authorization,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with self.opener(request, timeout=20) as response:
                raw = response.read()
                status = response.status
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")[:500]
            raise T212HTTPError(exc.code, message) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise T212Error(f"Trading 212 request failed: {exc}") from exc
        if not 200 <= status < 300:
            raise T212HTTPError(status, raw.decode("utf-8", errors="replace")[:500])
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise T212Error(f"Invalid JSON response from {endpoint}.") from exc

    def account_summary(self) -> dict[str, Any]:
        value = self.request("GET", "/equity/account/summary")
        if not isinstance(value, dict):
            raise T212Error("Account summary response was not a JSON object.")
        return value

    def positions(self) -> list[dict[str, Any]]:
        value = self.request("GET", "/equity/positions")
        if not isinstance(value, list):
            raise T212Error("Positions response was not a JSON list.")
        return value

    def instruments(self) -> list[dict[str, Any]]:
        cached = self.ledger.cached("instruments", 600, self.clock())
        if cached is not None:
            return cached
        value = self.request("GET", "/equity/metadata/instruments")
        if not isinstance(value, list):
            raise T212Error("Instrument response was not a JSON list.")
        self.ledger.cache("instruments", value, self.clock())
        return value

    def submit_market_order(
        self,
        intent_id: str,
        ticker: str,
        quantity: float,
        estimated_value: float = 0.0,
    ) -> dict[str, Any]:
        if not math.isfinite(quantity) or quantity == 0:
            raise T212Error("Order quantity must be nonzero and finite.")
        if not self.allow_order_posts:
            LOGGER.info(
                "DRY RUN: intended market order ticker=%s quantity=%.6f intent=%s",
                ticker,
                quantity,
                intent_id,
            )
            self.ledger.record_dry_run(
                intent_id, ticker, quantity, estimated_value
            )
            return {
                "status": "DRY_RUN",
                "intent_id": intent_id,
                "ticker": ticker,
                "quantity": quantity,
            }
        if not self.ledger.claim_order(intent_id, ticker, quantity):
            LOGGER.error(
                "Order intent %s already exists; refusing non-idempotent retry.",
                intent_id,
            )
            return {
                "status": "DUPLICATE_BLOCKED",
                "intent_id": intent_id,
                "ticker": ticker,
                "quantity": quantity,
            }
        try:
            response = self.request(
                "POST",
                "/equity/orders/market",
                {"ticker": ticker, "quantity": quantity, "extendedHours": False},
            )
        except T212HTTPError as exc:
            state = "REJECTED" if exc.status < 500 else "UNCERTAIN"
            self.ledger.finish_order(intent_id, state, error=str(exc))
            raise
        except Exception as exc:
            self.ledger.finish_order(intent_id, "UNCERTAIN", error=str(exc))
            raise
        self.ledger.finish_order(intent_id, "ACKNOWLEDGED", response=response)
        return {"status": "ACKNOWLEDGED", "intent_id": intent_id, "response": response}


def resolve_instrument(
    alias: str, instruments: list[dict[str, Any]], explicit_map: dict[str, str] | None = None
) -> dict[str, Any]:
    mapped = (explicit_map or {}).get(alias, alias)
    exact = [item for item in instruments if item.get("ticker") == mapped]
    matches = exact or [
        item for item in instruments
        if str(item.get("ticker", "")).split("_", 1)[0].upper() == mapped.upper()
        or str(item.get("shortName", "")).upper() == mapped.upper()
    ]
    if not matches:
        raise T212Error(f"No Trading 212 instrument matches target ticker {alias!r}.")
    if len(matches) > 1:
        choices = ", ".join(str(item.get("ticker")) for item in matches[:10])
        raise T212Error(f"Ambiguous instrument {alias!r}; use an exact ticker: {choices}.")
    return matches[0]


def build_order_plan(
    targets: list[Target],
    account_value: float,
    positions: list[dict[str, Any]],
    instruments: list[dict[str, Any]],
    account_currency: str,
    explicit_map: dict[str, str] | None = None,
) -> list[OrderIntent]:
    if not math.isfinite(account_value) or account_value <= 0:
        raise T212Error("Account value must be positive and finite.")
    instrument_by_ticker = {str(item.get("ticker")): item for item in instruments}
    position_by_ticker: dict[str, dict[str, Any]] = {}
    for position in positions:
        instrument = position.get("instrument", {})
        ticker = str(instrument.get("ticker", position.get("ticker", "")))
        if ticker:
            position_by_ticker[ticker] = position
    resolved: dict[str, tuple[Target, dict[str, Any]]] = {}
    for target in targets:
        instrument = resolve_instrument(target.ticker, instruments, explicit_map)
        ticker = str(instrument["ticker"])
        currency = str(instrument.get("currencyCode", "")).upper()
        if not currency or not account_currency or currency != target.price_currency:
            raise T212Error(
                f"{ticker} instrument currency {currency} does not match the target "
                f"quote currency {target.price_currency}."
            )
        if ticker in resolved:
            raise T212Error(f"Multiple target aliases resolve to {ticker}.")
        resolved[ticker] = (target, instrument)

    order_plan: list[OrderIntent] = []
    all_tickers = set(position_by_ticker) | set(resolved)
    for ticker in sorted(all_tickers):
        position = position_by_ticker.get(ticker, {})
        current_quantity = float(position.get("quantity", 0.0))
        target_entry = resolved.get(ticker)
        if target_entry:
            target, instrument = target_entry
            price = target.reference_price * target.fx_to_account
            target_weight = target.weight
        else:
            instrument = instrument_by_ticker.get(ticker, {})
            wallet_value = position.get("walletImpact", {}).get("currentValue")
            price = (
                float(wallet_value) / current_quantity
                if wallet_value is not None and current_quantity > 0 else 0.0
            )
            target_weight = 0.0
        if not math.isfinite(current_quantity) or current_quantity < 0:
            raise T212Error(f"Invalid current quantity for {ticker}.")
        if not math.isfinite(price) or price < 0:
            raise T212Error(f"Invalid reference price for {ticker}.")
        desired_quantity = target_weight * account_value / price if target_weight else 0.0
        delta = round(desired_quantity - current_quantity, 6)
        if abs(delta) < 0.000001:
            continue
        maximum = instrument.get("maxOpenQuantity")
        if maximum is not None and desired_quantity > float(maximum):
            raise T212Error(f"Target quantity exceeds maxOpenQuantity for {ticker}.")
        if delta < 0 and "quantityAvailableForTrading" in position:
            available = float(position["quantityAvailableForTrading"])
            if -delta > available + 0.000001:
                raise T212Error(f"Sell quantity exceeds available shares for {ticker}.")
        order_plan.append(OrderIntent(
            ticker=ticker,
            quantity=delta,
            estimated_value=abs(delta * price) if price > 0 else 0.0,
            reason="rebalance to target weight",
        ))
    return order_plan


def make_intent_id(run_id: str, ticker: str) -> str:
    raw = f"{run_id}|{ticker}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def execute_targets(
    target_file: Path,
    ledger: SQLiteLedger,
    now: dt.datetime | None = None,
    env: str | None = None,
    arm_demo_orders: bool = False,
    api_key: str | None = None,
    api_secret: str | None = None,
    run_id: str | None = None,
    max_age_hours: float = 24.0,
    dry_run: bool = False,
    client: T212Client | None = None,
    explicit_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    current_time = now or dt.datetime.now(dt.timezone.utc)
    targets, snapshot = load_targets(target_file, current_time, max_age_hours)
    enabled = (
        env == "demo" and arm_demo_orders and bool(api_key and api_secret) and not dry_run
    )
    if dry_run:
        LOGGER.info("Explicit --dry-run selected; no API calls or order POSTs will occur.")
    if arm_demo_orders and env != "demo":
        LOGGER.error("--arm-demo-orders without --env demo; refusing all order POSTs.")
    if env == "demo" and arm_demo_orders and not (api_key and api_secret):
        LOGGER.error("Demo arming requested without both API credentials; staying dry-run.")

    if enabled:
        api = client or T212Client(
            api_key or "",
            api_secret or "",
            ledger,
            env=env,
            arm_demo_orders=arm_demo_orders,
            dry_run=dry_run,
        )
        if not api.allow_order_posts:
            raise T212Error(
                "Demo execution flags and API client arming do not match."
            )
        summary = api.account_summary()
        positions = api.positions()
        instruments = api.instruments()
        account_value = float(summary.get("totalValue", 0))
        account_currency = str(summary.get("currency", "")).upper()
        available_cash = float(summary.get("cash", {}).get("availableToTrade", 0))
        ledger.save_snapshot(summary, positions)
    else:
        required_snapshot = {"portfolio_value", "currency", "available_cash", "positions"}
        missing = required_snapshot.difference(snapshot)
        if missing:
            raise T212Error(
                "Dry run requires dry_run_snapshot fields: "
                + ", ".join(sorted(missing))
                + "."
            )
        account_value = float(snapshot["portfolio_value"])
        account_currency = str(snapshot["currency"]).upper()
        dry_positions = snapshot.get("positions", {})
        if not isinstance(dry_positions, dict):
            raise T212Error("dry_run_snapshot.positions must map ticker to quantity.")
        positions = [
            {
                "instrument": {"ticker": ticker},
                "quantity": float(quantity),
                "quantityAvailableForTrading": float(quantity),
                "currentPrice": next(
                    (target.reference_price for target in targets if target.ticker == ticker),
                    0.0,
                ),
            }
            for ticker, quantity in dry_positions.items()
        ]
        instruments = [
            {"ticker": target.ticker, "currencyCode": target.price_currency}
            for target in targets
        ]
        available_cash = float(snapshot["available_cash"])
        api = None
    if not math.isfinite(available_cash) or available_cash < 0:
        raise T212Error("Available cash must be nonnegative and finite.")
    plan = build_order_plan(
        targets, account_value, positions, instruments, account_currency, explicit_map
    )
    estimated_buys = sum(
        order.estimated_value for order in plan if order.quantity > 0
    )
    if enabled and estimated_buys > available_cash + 0.01:
        raise T212Error(
            f"Buy plan ({estimated_buys:.2f}) exceeds available demo cash "
            f"({available_cash:.2f}); no orders submitted."
        )
    outcomes = []
    effective_run_id = run_id or dt.datetime.now(dt.timezone.utc).isoformat()
    for order in plan:
        intent_id = make_intent_id(effective_run_id, order.ticker)
        if not enabled:
            LOGGER.info(
                "DRY RUN: intended market order ticker=%s quantity=%.6f "
                "estimated_value=%.2f", order.ticker, order.quantity,
                order.estimated_value,
            )
            ledger.record_dry_run(
                intent_id, order.ticker, order.quantity, order.estimated_value
            )
            outcomes.append({
                "status": "DRY_RUN",
                "intent_id": intent_id,
                "ticker": order.ticker,
                "quantity": order.quantity,
                "estimated_value": order.estimated_value,
            })
        else:
            if api is None:
                raise T212Error("Armed Demo client was not initialized.")
            outcomes.append(api.submit_market_order(
                intent_id, order.ticker, order.quantity, order.estimated_value
            ))
    return {
        "mode": "demo_armed" if enabled else "dry_run",
        "account_value": account_value,
        "currency": account_currency,
        "orders": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trading 212 Demo API adapter.")
    parser.add_argument("--target-file", required=True)
    parser.add_argument("--state-db", default="runs/t212_state.sqlite3")
    parser.add_argument("--env", choices=("demo",), default=None)
    parser.add_argument("--arm-demo-orders", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-age-hours", type=float, default=24.0)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ledger = SQLiteLedger(Path(args.state_db))
    result = execute_targets(
        Path(args.target_file),
        ledger,
        env=args.env,
        arm_demo_orders=args.arm_demo_orders,
        api_key=os.environ.get("T212_API_KEY"),
        api_secret=os.environ.get("T212_API_SECRET"),
        run_id=args.run_id or f"{dt.date.today().isoformat()}-manual",
        max_age_hours=args.max_age_hours,
        dry_run=args.dry_run,
    )
    LOGGER.info("Execution result: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
