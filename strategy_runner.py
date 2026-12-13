"""Compute lagged per-strategy targets from local prices."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from ml_core import build_model_features, precompute_target_weights
from strategies.registry import BY_ID, spec_hash


SIGNAL_COLUMNS = ["date", "info_date", "ticker", "signal_id", "action", "target_weight"]
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))


@lru_cache(maxsize=None)
def previous_session(day: pd.Timestamp) -> pd.Timestamp:
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(day - pd.Timedelta(days=45)).date(),
        end_date=day.date(),
    )
    sessions = [pd.Timestamp(value).tz_localize(None) for value in schedule.index]
    earlier = [value for value in sessions if value < day]
    if not earlier:
        raise ValueError("No previous NYSE session found.")
    return earlier[-1]


def load_history(prices_file: Path) -> pd.DataFrame:
    frame = pd.read_csv(prices_file)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    if "adj_close" in frame.columns:
        frame["close"] = frame["adj_close"]
    return frame.sort_values(["ticker", "date"])


def is_rebalance_day(day: pd.Timestamp, previous: pd.Timestamp | None, frequency: str) -> bool:
    if frequency == "daily" or previous is None:
        return True
    if frequency == "monthly":
        return day.month != previous.month or day.year != previous.year
    if frequency == "quarterly":
        return (day.year, (day.month - 1) // 3) != (
            previous.year, (previous.month - 1) // 3
        )
    raise ValueError(f"Unknown rebalance frequency: {frequency}")


def write_signal_day(
    signals_file: Path,
    date: pd.Timestamp,
    info_date: pd.Timestamp,
    universe: tuple[str, ...],
    weights: dict[str, float],
    spec_id: str,
    action: str,
) -> int:
    existing: list[dict[str, str]] = []
    if signals_file.is_file():
        with signals_file.open(newline="", encoding="utf-8") as file:
            existing = list(csv.DictReader(file))
    key_date = date.strftime("%Y-%m-%d")
    if any(row.get("date") == key_date for row in existing):
        return 0
    rows = signal_rows(date, info_date, universe, weights, spec_id, action)
    atomic_write_signals(signals_file, existing + rows)
    return len(rows)


def signal_rows(
    date: pd.Timestamp, info_date: pd.Timestamp, universe: tuple[str, ...],
    weights: dict[str, float], spec_id: str, action: str,
) -> list[dict[str, str]]:
    return [{
        "date": date.strftime("%Y-%m-%d"),
        "info_date": info_date.strftime("%Y-%m-%d"),
        "ticker": ticker,
        "signal_id": spec_id,
        "action": action,
        "target_weight": f"{weights.get(ticker, 0.0):.12g}" if action == "target" else "",
    } for ticker in universe]


def atomic_write_signals(signals_file: Path, rows: list[dict[str, str]]) -> None:
    signals_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = signals_file.with_suffix(signals_file.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SIGNAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    try:
        temporary.replace(signals_file)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def next_session(day: pd.Timestamp) -> pd.Timestamp:
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(day + pd.Timedelta(days=1)).date(),
        end_date=(day + pd.Timedelta(days=14)).date(),
    )
    if schedule.empty:
        raise ValueError(f"No NYSE session found after {day.date()}.")
    return pd.Timestamp(schedule.index[0]).tz_localize(None)


def _strategy_history(
    groups: dict[str, pd.DataFrame],
    date_arrays: dict[str, np.ndarray],
    as_of: pd.Timestamp,
    spec_id: str,
    spec: object,
) -> pd.DataFrame:
    if spec_id in ("ml_logit", "ml_gbm", "rsi2_reversion"):
        window = None
    else:
        window = max(1, int(spec.warmup_days) + 1)
        lookback = max(
            (int(value) for value in spec.params.values() if isinstance(value, int)),
            default=0,
        )
        window = max(window, lookback + 1)
    selected = []
    cutoff = as_of.to_datetime64()
    for ticker, group in groups.items():
        end = int(np.searchsorted(date_arrays[ticker], cutoff, side="right"))
        start = 0 if window is None else max(0, end - window)
        if end > start:
            selected.append(group.iloc[start:end])
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=["date","ticker","close"])


def _precompute_trend_weights(
    history: pd.DataFrame, spec_id: str, spec: object
) -> dict[pd.Timestamp, dict[str, float]]:
    if spec_id not in ("trend_252", "trend_sma200"):
        return {}
    wide = history.pivot(index="date", columns="ticker", values="close").sort_index()
    if spec_id == "trend_252":
        active = wide.pct_change(int(spec.params["lookback"])) > 0
    else:
        window = int(spec.params["lookback"])
        active = wide > wide.rolling(window, min_periods=window).mean()
    result: dict[pd.Timestamp, dict[str, float]] = {}
    for day, row in active.iterrows():
        result[pd.Timestamp(day)] = {
            ticker: 1.0 / len(spec.universe)
            for ticker in spec.universe
            if ticker in row.index and pd.notna(row[ticker]) and bool(row[ticker])
        }
    return result


def _precompute_rsi2_weights(
    history: pd.DataFrame, spec: object
) -> dict[pd.Timestamp, dict[str, float]]:
    wide = history.pivot(index="date", columns="ticker", values="close").sort_index()
    indicators: dict[str, pd.DataFrame] = {}
    for ticker in spec.universe:
        ticker_rows = history[history["ticker"].astype(str) == ticker]
        if ticker_rows.empty:
            continue
        close = ticker_rows.set_index("date")["close"].astype(float)
        changes = close.diff()
        gains = changes.clip(lower=0).rolling(2).mean()
        losses = (-changes.clip(upper=0)).rolling(2).mean()
        rsi = 100 - 100 / (1 + gains / losses.replace(0, np.nan))
        observed = close.reindex(wide.index)

        def carried(indicator: pd.Series) -> pd.Series:
            aligned = indicator.reindex(wide.index)
            return aligned.ffill().where(observed.isna(), aligned)

        indicators[ticker] = pd.DataFrame({
            "close": observed.ffill(),
            "rsi": carried(rsi),
            "sma200": carried(close.rolling(int(spec.params["sma_entry"])).mean()),
            "sma5": carried(close.rolling(int(spec.params["sma_exit"])).mean()),
            "observed_count": observed.notna().astype(np.int64).cumsum(),
        })

    active_by_ticker: dict[str, np.ndarray] = {}
    for ticker, values in indicators.items():
        held_days = 0
        active = np.zeros(len(values), dtype=bool)
        closes = values["close"].to_numpy(dtype=float)
        rsis = values["rsi"].to_numpy(dtype=float)
        sma200 = values["sma200"].to_numpy(dtype=float)
        sma5 = values["sma5"].to_numpy(dtype=float)
        observed_counts = values["observed_count"].to_numpy(dtype=np.int64)
        for index, close in enumerate(closes):
            if observed_counts[index] < int(spec.warmup_days) or np.isnan(close):
                continue
            if held_days:
                held_days += 1
                if close > sma5[index] or held_days > int(spec.params["max_hold"]):
                    held_days = 0
            elif (
                not np.isnan(rsis[index])
                and rsis[index] < int(spec.params["rsi_entry"])
                and close > sma200[index]
            ):
                held_days = 1
            active[index] = held_days > 0
        active_by_ticker[ticker] = active

    result: dict[pd.Timestamp, dict[str, float]] = {}
    for index, day in enumerate(wide.index):
        result[pd.Timestamp(day)] = {
            ticker: 1.0 / len(spec.universe)
            for ticker, active in active_by_ticker.items()
            if active[index]
        }
    return result


def run_strategy(
    spec_id: str,
    prices_file: Path,
    root: Path | None = None,
    *,
    replay: bool = False,
    start_date: str | None = None,
) -> dict[str, int]:
    spec = BY_ID.get(spec_id)
    if spec is None:
        raise KeyError(f"Unknown strategy: {spec_id}")
    if not spec.enabled:
        return {"processed": 0, "appended": 0}
    history = load_history(prices_file)
    output_root = root or (DATA_DIR / "replay" if replay else DATA_DIR / "strategies")
    output_dir = output_root / spec.id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "exports").mkdir(parents=True, exist_ok=True)
    signals_file = output_dir / "signals.csv"
    existing_rows: list[dict[str, str]] = []
    if signals_file.is_file() and signals_file.stat().st_size:
        with signals_file.open(newline="", encoding="utf-8") as file:
            existing_rows = list(csv.DictReader(file))
    expected_tickers = set(spec.universe)
    rows_by_date: dict[str, set[str]] = {}
    for row in existing_rows:
        rows_by_date.setdefault(row["date"], set()).add(row["ticker"].upper())
    incomplete = [
        day for day, tickers in rows_by_date.items() if tickers != expected_tickers
    ]
    if incomplete:
        raise ValueError(
            f"{spec_id} has incomplete historical signal rows on "
            + ", ".join(sorted(incomplete)[:5])
        )
    processed_dates = {row["date"] for row in existing_rows}
    dates = sorted(history["date"].unique())
    module = importlib.import_module(f"strategies.{spec_id}")
    session_schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(pd.Timestamp(dates[0]) - pd.Timedelta(days=45)).date(),
        end_date=(pd.Timestamp(dates[-1]) + pd.Timedelta(days=14)).date(),
    )
    calendar_sessions = [
        pd.Timestamp(value).tz_localize(None) for value in session_schedule.index
    ]
    previous_sessions = {
        calendar_sessions[index]: calendar_sessions[index - 1]
        for index in range(1, len(calendar_sessions))
    }
    groups = {
        str(ticker): group.reset_index(drop=True)
        for ticker, group in history.groupby("ticker", sort=False)
    }
    date_arrays = {
        ticker: group["date"].to_numpy(dtype="datetime64[ns]")
        for ticker, group in groups.items()
    }
    ml_targets: dict[pd.Timestamp, dict[str, float]] = {}
    if spec_id in ("ml_logit", "ml_gbm"):
        ml_history = history[history["ticker"].isin(spec.universe)]
        ml_features = build_model_features(ml_history)
        model_as_of_dates = []
        for value in dates:
            day = pd.Timestamp(value)
            if replay and start_date and day.date() < pd.Timestamp(start_date).date():
                continue
            if not replay and day.date() < pd.Timestamp(spec.started_on).date():
                continue
            info_date = previous_sessions.get(day)
            if info_date is not None:
                model_as_of_dates.append(info_date)
        if dates:
            model_as_of_dates.append(pd.Timestamp(dates[-1]))
        ml_targets = precompute_target_weights(
            ml_features, model_as_of_dates, "logit" if spec_id == "ml_logit" else "gbm",
            spec.id, output_dir, spec.universe, float(spec.params["enter_margin"]),
        )
    precomputed = _precompute_trend_weights(history, spec_id, spec)
    if spec_id == "rsi2_reversion":
        precomputed = _precompute_rsi2_weights(history, spec)
    processed = 0
    appended = 0
    previous_day: pd.Timestamp | None = None
    new_rows: list[dict[str, str]] = []
    for day in dates:
        day = pd.Timestamp(day)
        if replay and start_date and day.date() < pd.Timestamp(start_date).date():
            previous_day = day
            continue
        if not replay and day.date() < pd.Timestamp(spec.started_on).date():
            previous_day = day
            continue
        if day.strftime("%Y-%m-%d") in processed_dates:
            previous_day = day
            continue
        info_date = previous_sessions.get(day)
        if info_date is None:
            continue
        causal_history = _strategy_history(groups, date_arrays, info_date, spec_id, spec)
        if causal_history["ticker"].nunique() == 0:
            continue
        first_signal_day = not existing_rows and not new_rows
        rebalance = first_signal_day or is_rebalance_day(day, previous_day, spec.rebalance)
        if not rebalance:
            weights = {}
            action = "hold"
        elif precomputed:
            weights = precomputed.get(info_date, {})
        elif spec_id in ("ml_logit", "ml_gbm"):
            weights = ml_targets.get(info_date, {})
        else:
            weights = module.target_weights(causal_history, info_date, spec)
        full_weights = {ticker: float(weights.get(ticker, 0.0)) for ticker in spec.universe}
        weights = full_weights
        if sum(weights.values()) > 1.0000001:
            raise ValueError(f"{spec_id} target weights sum above 1.")
        if rebalance:
            action = "target"
        day_rows = signal_rows(day, info_date, spec.universe, weights, spec_id, action)
        new_rows.extend(day_rows)
        processed += 1
        appended += len(day_rows)
        previous_day = day
    if new_rows:
        atomic_write_signals(signals_file, existing_rows + new_rows)
    if dates:
        last_close = pd.Timestamp(dates[-1])
        latest_history = _strategy_history(groups, date_arrays, last_close, spec_id, spec)
        execute_on = next_session(last_close)
        all_signal_rows = existing_rows + new_rows
        target_rows = [row for row in all_signal_rows if row.get("action") == "target"]
        has_targets = bool(target_rows)
        next_rebalance = is_rebalance_day(execute_on, last_close, spec.rebalance)
        if not has_targets or next_rebalance:
            if precomputed:
                preview_weights = precomputed.get(last_close, {})
            elif spec_id in ("ml_logit", "ml_gbm"):
                preview_weights = ml_targets.get(last_close, {})
            else:
                preview_weights = module.target_weights(latest_history, last_close, spec)
        else:
            latest_target_date = max(row["date"] for row in target_rows)
            preview_weights = {
                row["ticker"]: float(row.get("target_weight") or 0)
                for row in target_rows if row["date"] == latest_target_date
            }
        pending = {
            "info_date": last_close.strftime("%Y-%m-%d"),
            "execute_on": execute_on.strftime("%Y-%m-%d"),
            "action": "target" if not has_targets or next_rebalance else "hold",
            "weights": {
                ticker: float(preview_weights.get(ticker, 0.0))
                for ticker in spec.universe
            },
        }
        if not has_targets:
            pending["initial_purchase_on_first_session"] = True
            pending["message"] = "initial purchase on first session"
        pending_path = output_dir / "pending_targets.json"
        temporary = pending_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(pending, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        try:
            temporary.replace(pending_path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
    return {"processed": processed, "appended": appended}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import argparse as ap
    parser = ap.ArgumentParser(description="Generate isolated local strategy signals.")
    parser.add_argument("--prices-file", default=str(DATA_DIR / "prices.csv"))
    parser.add_argument("--strategies-dir", default=str(DATA_DIR / "strategies"))
    parser.add_argument("--strategy", action="append")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--start-date")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ids = tuple(args.strategy or [spec.id for spec in BY_ID.values() if spec.enabled])
    results = {}
    for spec_id in ids:
        try:
            root = Path(args.strategies_dir) if not args.replay else DATA_DIR / "replay"
            results[spec_id] = run_strategy(
                spec_id, Path(args.prices_file), root, replay=args.replay,
                start_date=args.start_date,
            )
            if args.replay:
                from paper_ledger import run_ledger
                replay_dir = root / spec_id
                results[spec_id]["ledger"] = run_ledger(
                    replay_dir / "signals.csv", Path(args.prices_file),
                    replay_dir / "paper_state.sqlite", replay_dir / "exports",
                    fee_bps=1.0, slippage_bps=4.0, cash_ticker="BIL",
                    start_date=args.start_date,
                )
        except Exception as exc:
            print(f"{spec_id}: failed: {exc}")
            return 1
    print({"spec_hashes": {spec_id: spec_hash(BY_ID[spec_id]) for spec_id in ids},
           "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
