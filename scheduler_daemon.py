"""Schedule local paper-ledger jobs around US market open and close."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

from paper_ledger import import_external_snapshot, run_ledger
from strategies.registry import SPECS


NEW_YORK = ZoneInfo("America/New_York")
LOGGER = logging.getLogger("scheduler")
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", "./runs"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Schedule local-file paper ledger processing; no broker connections."
    )
    parser.add_argument("--mode", choices=("once", "daemon"), default="daemon")
    parser.add_argument("--session", choices=("open", "close"), default="close")
    parser.add_argument(
        "--open-offset-minutes", type=int, default=5,
        help="Signed minutes from 09:30 America/New_York.",
    )
    parser.add_argument(
        "--close-offset-minutes", type=int, default=60,
        help="Signed minutes from the actual close, including early closes.",
    )
    parser.add_argument("--signals-file", default=str(DATA_DIR / "signals.csv"))
    parser.add_argument("--prices-file", default=str(DATA_DIR / "prices.csv"))
    parser.add_argument("--external-snapshot")
    parser.add_argument("--state-db", default=str(DATA_DIR / "paper_state.sqlite"))
    parser.add_argument("--export-dir", default=str(DATA_DIR / "exports"))
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=4.0)
    parser.add_argument("--default-weight", type=float, default=0.10)
    parser.add_argument("--cash-ticker", default="BIL")
    parser.add_argument("--strategies-dir", default=str(DATA_DIR / "strategies"))
    parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.initial_cash) or args.initial_cash <= 0
        or not math.isfinite(args.fee_bps) or not 0 <= args.fee_bps < 10_000
        or not math.isfinite(args.slippage_bps)
        or not 0 <= args.slippage_bps < 10_000
    ):
        parser.error("Initial cash must be positive; fee/slippage bps must be in [0, 10000).")
    if not 0 < args.default_weight <= 1:
        parser.error("--default-weight must be in (0, 1].")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler()],
        force=True,
    )


def next_session_run(
    now: dt.datetime,
    session: str,
    open_offset_minutes: int = 5,
    close_offset_minutes: int = 5,
) -> dt.datetime:
    """Return the next NYSE open/close offset, accounting for holidays and early closes."""
    if session not in ("open", "close"):
        raise ValueError("session must be 'open' or 'close'.")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    local_now = now.astimezone(NEW_YORK)
    end_date = local_now.date() + dt.timedelta(days=45)
    business_days = set(pd.bdate_range(local_now.date(), end_date).date)
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=local_now.date(), end_date=end_date
    )
    for session_date, row in schedule.iterrows():
        if session_date.date() not in business_days:
            continue
        market_open = row["market_open"].to_pydatetime().astimezone(NEW_YORK)
        market_close = row["market_close"].to_pydatetime().astimezone(NEW_YORK)
        offset = open_offset_minutes if session == "open" else close_offset_minutes
        base = market_open if session == "open" else market_close
        trigger = base + dt.timedelta(minutes=offset)
        if trigger >= local_now:
            return trigger
    raise RuntimeError("No NYSE sessions found in the next 45 days.")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def latest_price_date(prices_file: Path) -> dt.date | None:
    if not prices_file.is_file():
        return None
    try:
        frame = pd.read_csv(prices_file, usecols=["date"])
        dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    return dates.max().date() if not dates.empty else None


def last_completed_session(now: dt.datetime) -> dt.date:
    local_now = now.astimezone(NEW_YORK)
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=local_now.date() - dt.timedelta(days=14),
        end_date=local_now.date(),
    )
    completed = [
        row["market_close"].to_pydatetime().astimezone(NEW_YORK).date()
        for _, row in schedule.iterrows()
        if row["market_close"].to_pydatetime().astimezone(NEW_YORK) <= local_now
    ]
    if not completed:
        raise RuntimeError("No completed NYSE session found in prior 14 days.")
    return completed[-1]


def run_once(
    args: argparse.Namespace,
    now: dt.datetime | None = None,
    ledger_runner: Callable[..., dict[str, Any]] = run_ledger,
) -> dict[str, Any]:
    """Run the local ledger once and persist dashboard status and timing."""
    current = now or dt.datetime.now(NEW_YORK)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    current = current.astimezone(NEW_YORK)
    runs_dir = Path(args.runs_dir).resolve()
    status_path = runs_dir / f"scheduler_status_{args.session}.json"
    started = time.monotonic()
    status: dict[str, Any] = {
        "job": "paper_ledger",
        "session": args.session,
        "state": "running",
        "started_at": current.isoformat(),
        "finished_at": None,
        "elapsed_seconds": None,
        "result": None,
        "error": None,
    }
    atomic_json(status_path, status)
    expected_date = last_completed_session(current)
    available_date = latest_price_date(Path(args.prices_file).resolve())
    if available_date is None or available_date < expected_date:
        status.update({
            "state": "waiting_for_data",
            "expected_price_date": expected_date.isoformat(),
            "latest_price_date": available_date.isoformat() if available_date else None,
            "finished_at": dt.datetime.now(NEW_YORK).isoformat(),
        })
        atomic_json(status_path, status)
        LOGGER.warning(
            "Waiting for prices through %s; latest available date is %s.",
            expected_date, available_date,
        )
        return status
    try:
        if args.external_snapshot:
            snapshot_id = import_external_snapshot(
                Path(args.external_snapshot).resolve(), Path(args.state_db).resolve()
            )
            status["snapshot_id"] = snapshot_id
        strategies_root = Path(args.strategies_dir).resolve()
        prices_path = Path(args.prices_file).resolve()
        if prices_path.is_file() and strategies_root.parent.is_dir():
            from strategy_runner import run_strategy
            isolated_results = {}
            for spec in SPECS:
                if not spec.enabled:
                    continue
                spec_status_path = runs_dir / f"scheduler_status_{spec.id}.json"
                spec_status = {"job": "paper_ledger", "strategy": spec.id,
                               "session": args.session, "state": "running",
                               "started_at": current.isoformat()}
                atomic_json(spec_status_path, spec_status)
                try:
                    runner_result = run_strategy(spec.id, prices_path, strategies_root)
                    spec_dir = strategies_root / spec.id
                    ledger_result = ledger_runner(
                        spec_dir / "signals.csv", prices_path,
                        spec_dir / "paper_state.sqlite", spec_dir / "exports",
                        args.initial_cash, args.fee_bps, args.slippage_bps,
                        args.default_weight, args.cash_ticker, spec.started_on,
                    )
                    spec_status.update({"state": "complete", "result": ledger_result,
                                        "runner": runner_result,
                                        "finished_at": dt.datetime.now(NEW_YORK).isoformat()})
                except Exception as exc:
                    spec_status.update({"state": "failed", "error": str(exc),
                                        "finished_at": dt.datetime.now(NEW_YORK).isoformat()})
                    LOGGER.exception("Scheduled strategy %s failed.", spec.id)
                atomic_json(spec_status_path, spec_status)
                isolated_results[spec.id] = spec_status
            status["strategies"] = isolated_results
            states = [result["state"] for result in isolated_results.values()]
            failed_count = sum(state == "failed" for state in states)
            status["state"] = (
                "complete" if not failed_count
                else "failed" if failed_count == len(states)
                else "partial"
            )
        if not (prices_path.is_file() and strategies_root.parent.is_dir()):
            result = ledger_runner(
                Path(args.signals_file).resolve(),
                Path(args.prices_file).resolve(),
                Path(args.state_db).resolve(),
                Path(args.export_dir).resolve(),
                args.initial_cash,
                args.fee_bps,
                args.slippage_bps,
                args.default_weight,
                args.cash_ticker,
            )
            status["result"] = result
        if status["state"] == "running":
            status["state"] = "complete"
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = str(exc)
        status["finished_at"] = dt.datetime.now(NEW_YORK).isoformat()
        status["elapsed_seconds"] = round(time.monotonic() - started, 3)
        atomic_json(status_path, status)
        LOGGER.exception("Scheduled %s paper-ledger job failed.", args.session)
        raise
    status["finished_at"] = dt.datetime.now(NEW_YORK).isoformat()
    status["elapsed_seconds"] = round(time.monotonic() - started, 3)
    atomic_json(status_path, status)
    LOGGER.info(
        "Scheduled %s ledger job completed in %.3fs.",
        args.session, status["elapsed_seconds"],
    )
    return status


def wait_until(target: dt.datetime, sleeper: Callable[[float], None] = time.sleep) -> None:
    while True:
        remaining = (target - dt.datetime.now(NEW_YORK)).total_seconds()
        if remaining <= 0:
            return
        sleeper(min(remaining, 30.0))


def run_scheduler(
    args: argparse.Namespace,
    now_fn: Callable[[], dt.datetime] = lambda: dt.datetime.now(NEW_YORK),
    sleeper: Callable[[float], None] = time.sleep,
    once_runner: Callable[[argparse.Namespace], dict[str, Any]] = run_once,
) -> None:
    while True:
        trigger = next_session_run(
            now_fn(), args.session, args.open_offset_minutes, args.close_offset_minutes
        )
        LOGGER.info("Next %s paper-ledger run at %s.", args.session, trigger.isoformat())
        wait_until(trigger, sleeper)
        try:
            result = once_runner(args)
            waited = 0
            while result.get("state") == "waiting_for_data" and waited < 3 * 60 * 60:
                sleeper(10 * 60)
                waited += 10 * 60
                result = once_runner(args)
            if result.get("state") == "waiting_for_data":
                status = {
                    "job": "paper_ledger", "session": args.session,
                    "state": "failed",
                    "finished_at": dt.datetime.now(NEW_YORK).isoformat(),
                    "error": "Prices did not catch up within 3 hours.",
                }
                atomic_json(Path(args.runs_dir) / f"scheduler_status_{args.session}.json", status)
        except Exception as exc:
            LOGGER.exception("Per-strategy scheduled job failed: %s", exc)
            status = {
                "job": "paper_ledger", "session": args.session,
                "state": "failed", "finished_at": dt.datetime.now(NEW_YORK).isoformat(),
                "error": str(exc),
            }
            atomic_json(Path(args.runs_dir) / "scheduler_status_close.json", status)
        if args.mode == "once":
            return


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    resolved_paths = {
        "prices_file": Path(args.prices_file).resolve(),
        "strategies_dir": Path(args.strategies_dir).resolve(),
        "runs_dir": Path(args.runs_dir).resolve(),
        "state_db": Path(args.state_db).resolve(),
        "export_dir": Path(args.export_dir).resolve(),
    }
    if not resolved_paths["prices_file"].parent.is_dir():
        LOGGER.error("Prices parent directory does not exist: %s",
                     resolved_paths["prices_file"].parent)
        return 1
    LOGGER.info("Resolved scheduler paths: %s", resolved_paths)
    LOGGER.info(
        "Starting local-only scheduler: mode=%s session=%s open_offset=%d "
        "close_offset=%d state_db=%s",
        args.mode, args.session, args.open_offset_minutes,
        args.close_offset_minutes, args.state_db,
    )
    run_scheduler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
