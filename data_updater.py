"""Download and validate local daily adjusted closes. This is the only network service."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import time
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf


LOGGER = logging.getLogger("data_updater")
DEFAULT_UNIVERSE = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "BIL")
NEW_YORK = ZoneInfo("America/New_York")
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))


def validate_prices(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("No adjusted-close rows downloaded.")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if "adj_close" not in frame:
        frame["adj_close"] = frame["close"]
    if "dividend" not in frame:
        frame["dividend"] = 0.0
    if "volume" not in frame:
        frame["volume"] = 0.0
    frame["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce")
    frame["dividend"] = pd.to_numeric(frame["dividend"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    if frame[["date", "ticker", "close", "adj_close", "dividend", "volume"]].isna().any().any():
        raise ValueError("Downloaded prices contain NaN or missing fields.")
    if (
        (frame[["close", "adj_close"]] <= 0).any().any()
        or (frame["dividend"] < 0).any()
        or (frame["volume"] < 0).any()
    ):
        raise ValueError("Downloaded prices contain invalid prices, dividends, or volume.")
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("Downloaded prices contain duplicate date/ticker rows.")

    for ticker, group in frame.sort_values("date").groupby("ticker"):
        moves = group["adj_close"].pct_change().abs()
        for value in moves[moves > 0.25].dropna():
            LOGGER.warning("Large daily move for %s: %.1f%%", ticker, value * 100)

    dates = sorted(pd.Timestamp(value) for value in frame["date"].unique())
    start, end = dates[0], dates[-1]
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=start.date(), end_date=end.date()
    )
    calendar_dates = set(schedule.index.normalize())
    observed = set(pd.DatetimeIndex(dates).normalize())
    missing = sorted(calendar_dates - observed)
    if missing:
        LOGGER.warning("NYSE calendar dates missing from combined prices: %s",
                       ", ".join(day.strftime("%Y-%m-%d") for day in missing[:10]))
    return frame[["date", "ticker", "close", "adj_close", "dividend", "volume"]].sort_values(["date", "ticker"])


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def last_completed_session(now: dt.datetime) -> pd.Timestamp:
    local_now = now.astimezone(NEW_YORK)
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(local_now.date() - dt.timedelta(days=14)),
        end_date=local_now.date(),
    )
    completed = [
        row["market_close"].to_pydatetime().astimezone(NEW_YORK)
        for _, row in schedule.iterrows()
        if row["market_close"].to_pydatetime().astimezone(NEW_YORK) <= local_now
    ]
    if not completed:
        raise RuntimeError("No completed NYSE session found in the prior 14 days.")
    return pd.Timestamp(completed[-1].date())


def is_trading_day(day: dt.date) -> bool:
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=day, end_date=day
    )
    return not schedule.empty


def update_prices(
    tickers: tuple[str, ...],
    start: str,
    output: Path,
    *,
    now: dt.datetime | None = None,
    downloader: Callable[[tuple[str, ...], str, str], pd.DataFrame] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    attempts: int | None = None,
    backoff_seconds: int = 600,
) -> bool:
    """Fetch and atomically replace prices only when the latest session is present."""
    initial_now = now or dt.datetime.now(NEW_YORK)
    if initial_now.tzinfo is None or initial_now.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    if attempts is None:
        attempts = 16 if is_trading_day(initial_now.astimezone(NEW_YORK).date()) else 1
    if attempts < 1:
        raise ValueError("attempts must be at least one.")
    for attempt in range(1, attempts + 1):
        run_now = now or dt.datetime.now(NEW_YORK)
        if run_now.tzinfo is None or run_now.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")
        local_now = run_now.astimezone(NEW_YORK)
        end = (local_now.date() + dt.timedelta(days=1)).isoformat()
        try:
            download = downloader or download_prices
            frame = validate_prices(download(tickers, start, end))
            latest = pd.to_datetime(frame["date"]).max().normalize()
            expected = last_completed_session(local_now)
            if latest < expected:
                LOGGER.warning(
                    "Downloaded prices stop at %s before last completed NYSE session %s; keeping previous file.",
                    latest.date(), expected.date(),
                )
                raise ValueError("Downloaded price history is behind the last completed session.")
            atomic_write_csv(frame, output)
            LOGGER.info("Wrote %d validated price rows to %s.", len(frame), output)
            return True
        except Exception as exc:
            LOGGER.warning("Data update attempt %d/%d failed: %s", attempt, attempts, exc)
            if attempt < attempts:
                sleeper(backoff_seconds)
    return False


def download_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(
        list(dict.fromkeys(tickers)), start=start, end=end,
        auto_adjust=False, actions=True, progress=False, group_by="ticker",
        threads=False,
    )
    rows: list[dict[str, object]] = []
    if isinstance(raw.columns, pd.MultiIndex):
        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                raise ValueError(f"No adjusted-close data downloaded for {ticker}.")
            fields = raw[ticker]
            if "Adj Close" not in fields:
                raise ValueError(f"No adjusted-close data downloaded for {ticker}.")
            data = pd.DataFrame({
                "close": fields["Close"],
                "adj_close": fields["Adj Close"],
                "dividend": fields["Dividends"] if "Dividends" in fields else 0.0,
                "volume": fields["Volume"] if "Volume" in fields else 0.0,
            }).dropna(subset=["close", "adj_close"])
            rows.extend({
                "date": day.strftime("%Y-%m-%d"), "ticker": ticker,
                "close": float(row["close"]), "adj_close": float(row["adj_close"]),
                "dividend": float(row["dividend"]), "volume": float(row["volume"]),
            } for day, row in data.iterrows())
    else:
        if "Close" not in raw or "Adj Close" not in raw:
            raise ValueError("Downloaded data has no Close and Adj Close columns.")
        data = pd.DataFrame({
            "close": raw["Close"], "adj_close": raw["Adj Close"],
            "dividend": raw["Dividends"] if "Dividends" in raw else 0.0,
            "volume": raw["Volume"] if "Volume" in raw else 0.0,
        }).dropna(subset=["close", "adj_close"])
        rows.extend({
            "date": day.strftime("%Y-%m-%d"), "ticker": tickers[0],
            "close": float(row["close"]), "adj_close": float(row["adj_close"]),
            "dividend": float(row["dividend"]), "volume": float(row["volume"]),
        } for day, row in data.iterrows())
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download local adjusted-close research data.")
    parser.add_argument("--mode", choices=("once", "daemon"), default="once")
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_UNIVERSE))
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end")
    parser.add_argument("--output", default=str(DATA_DIR / "prices.csv"))
    args = parser.parse_args(argv)
    args.tickers = tuple(dict.fromkeys(str(t).upper() for t in args.tickers))
    if "BIL" not in args.tickers:
        args.tickers += ("BIL",)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    def run_once() -> bool:
        return update_prices(args.tickers, args.start, Path(args.output))
    if args.mode == "once":
        return 0 if run_once() else 1
    while True:
        run_once()
        now = dt.datetime.now(NEW_YORK)
        schedule = mcal.get_calendar("NYSE").schedule(
            start_date=now.date(), end_date=(now + dt.timedelta(days=45)).date()
        )
        target = None
        for _, row in schedule.iterrows():
            close = row["market_close"].to_pydatetime().astimezone(NEW_YORK) + dt.timedelta(minutes=20)
            if close >= now:
                target = close
                break
        if target is None:
            LOGGER.error("Could not find a future NYSE close.")
            return 1
        time.sleep(max(1.0, (target - dt.datetime.now(NEW_YORK)).total_seconds()))


if __name__ == "__main__":
    raise SystemExit(main())


