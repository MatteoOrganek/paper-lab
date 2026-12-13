"""Point-in-time historical earnings-event simulation; no live orders or broker access.

Install:
    python -m pip install numpy pandas scikit-learn yfinance

Examples:
    python earnings_sim.py --events-file earnings.csv
    python earnings_sim.py --events-file earnings.json --decision-cutoff after_close
    python earnings_sim.py --use-synthetic-events
    python earnings_sim.py --selftest

If --events-file is omitted, runs/sample_events.csv is used when present.
Otherwise provide an event file or explicitly pass --use-synthetic-events.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import logging
import math
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_TICKERS = ("SPY", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META")
EVENT_FACTORS = (
    "eps_surprise_pct",
    "revenue_surprise_pct",
    "guidance_score",
    "call_sentiment_score",
    "pre_earnings_runup_pct",
    "implied_move_pct",
)
PRICE_FEATURES = (
    "price_return_5",
    "price_return_21",
    "price_return_63",
    "price_return_252",
    "price_volatility_21",
    "price_volatility_63",
    "price_distance_sma_50",
    "price_distance_sma_200",
)
MODEL_FEATURES = EVENT_FACTORS + PRICE_FEATURES
RULE_WEIGHTS = {
    "eps_surprise_pct": 0.35,
    "revenue_surprise_pct": 0.25,
    "guidance_score": 0.25,
    "call_sentiment_score": 0.15,
}
RULE_ENTRY_SCORE = 0.25
ML_ENTRY_PROBABILITY = 0.55
ML_EXIT_PROBABILITY = 0.45
ANNUALIZATION = 252
NEW_YORK = ZoneInfo("America/New_York")
LIMITATIONS = (
    "Yahoo prices and external factors are unofficial and may be inaccurate or revised.",
    "Synthetic event factors are placeholders, not historical observations.",
    "Ticker selection and survivorship can bias results.",
    "Earnings gaps and spreads can make actual costs materially wider than assumed.",
    "Cash earns zero; this is a simplifying assumption.",
    "One historical run is not evidence of future performance.",
)
LOGGER = logging.getLogger("earnings_sim")


@dataclass(frozen=True)
class Config:
    tickers: tuple[str, ...]
    start: str
    end: str
    events_file: str | None
    use_synthetic_events: bool
    decision_cutoff: str
    lag: int
    horizon: int
    max_hold_days: int
    train_years: int
    test_months: int
    cost_bps: float
    seed: int
    out_dir: str
    no_cache: bool
    selftest: bool


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Historical earnings-event simulation; never connects to a broker."
    )
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--events-file")
    parser.add_argument("--use-synthetic-events", action="store_true")
    parser.add_argument(
        "--decision-cutoff", choices=("pre_close", "after_close"), default="pre_close"
    )
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--max-hold-days", type=int, default=5)
    parser.add_argument("--train-years", type=int, default=4)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.lag < 0 or args.horizon < 1 or args.max_hold_days < 1:
        parser.error("--lag must be nonnegative; horizon and max-hold-days must be positive")
    if args.train_years < 1 or args.test_months < 1 or args.cost_bps < 0:
        parser.error("train/test periods must be positive and --cost-bps nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.events_file and args.use_synthetic_events:
        parser.error("choose --events-file or --use-synthetic-events, not both")
    try:
        start = pd.Timestamp(args.start).date().isoformat()
        end = pd.Timestamp(args.end).date().isoformat()
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid --start or --end date: {exc}")
    if start >= end:
        parser.error("--start must be earlier than --end")
    return Config(
        tickers=tuple(dict.fromkeys(ticker.upper() for ticker in args.tickers)),
        start=start,
        end=end,
        events_file=args.events_file,
        use_synthetic_events=args.use_synthetic_events,
        decision_cutoff=args.decision_cutoff,
        lag=args.lag,
        horizon=args.horizon,
        max_hold_days=args.max_hold_days,
        train_years=args.train_years,
        test_months=args.test_months,
        cost_bps=args.cost_bps,
        seed=args.seed,
        out_dir=args.out_dir,
        no_cache=args.no_cache,
        selftest=args.selftest,
    )


def configure_logging(run_dir: Path) -> None:
    LOGGER.setLevel(logging.DEBUG)
    LOGGER.propagate = False
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(console)
    LOGGER.addHandler(file_handler)


def close_logging() -> None:
    for handler in LOGGER.handlers[:]:
        handler.flush()
        handler.close()
        LOGGER.removeHandler(handler)


def timed_stage(name: str, started: float) -> None:
    LOGGER.info("%s completed in %.2f seconds", name, time.perf_counter() - started)


def normalize_prices(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    wanted = ("Open", "High", "Low", "Close", "Volume")
    fields: dict[str, pd.Series] = {}
    if isinstance(data.columns, pd.MultiIndex):
        for field in wanted:
            matches = [
                column for column in data.columns
                if any(str(part).casefold() == field.casefold() for part in column)
            ]
            matches = [
                column for column in matches
                if any(str(part).upper() == ticker.upper() for part in column)
            ] or matches
            if matches:
                fields[field] = data[matches[0]]
    else:
        names = {str(column).casefold(): column for column in data.columns}
        for field in wanted:
            if field.casefold() in names:
                fields[field] = data[names[field.casefold()]]
    if "Close" not in fields:
        raise RuntimeError(f"{ticker}: downloaded data has no Close column")
    frame = pd.DataFrame(fields, index=data.index)
    dates = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    frame.index = dates.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.apply(pd.to_numeric, errors="coerce")


def download_prices(
    ticker: str, start: str, end: str, cache_dir: Path, no_cache: bool
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{ticker}_{start}_{end}.csv"
    if cache.exists() and not no_cache:
        frame = pd.read_csv(cache, index_col=0, parse_dates=True)
        return normalize_prices(frame, ticker)
    LOGGER.info("Downloading adjusted daily OHLCV for %s", ticker)
    try:
        raw = yf.download(
            ticker, start=start, end=end, auto_adjust=True,
            progress=False, actions=False, threads=False,
        )
    except Exception as exc:
        raise RuntimeError(f"{ticker}: Yahoo Finance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker}: Yahoo Finance returned no rows for {start}..{end}")
    frame = normalize_prices(raw, ticker)
    if frame.empty:
        raise RuntimeError(f"{ticker}: no usable OHLCV rows were downloaded")
    frame.to_csv(cache, index_label="Date")
    return frame


def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Earnings events file not found: {path}. Provide --events-file, place "
            "sample_events.csv in --out-dir, or explicitly pass --use-synthetic-events."
        )
    if path.suffix.casefold() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("events", payload) if isinstance(payload, dict) else payload
        if isinstance(records, dict):
            records = [records]
        frame = pd.DataFrame(records)
    else:
        frame = pd.read_csv(path)
    if "ticker" not in frame or "event_date" not in frame:
        raise ValueError(f"{path}: events require at least ticker and event_date columns")
    frame = frame.copy()
    frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce").dt.normalize()
    if frame["event_date"].isna().any() or (frame["ticker"] == "").any():
        raise ValueError(f"{path}: ticker and event_date values must be valid")
    if "session_timing" not in frame:
        frame["session_timing"] = "UNKNOWN"
    if "known_timestamp" not in frame:
        frame["known_timestamp"] = None
    for factor in EVENT_FACTORS:
        if factor not in frame:
            frame[factor] = np.nan
        frame[factor] = pd.to_numeric(frame[factor], errors="coerce")
    return frame.reset_index(drop=True)


def make_synthetic_events(
    tickers: tuple[str, ...], start: str, end: str, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, end)
    rows = []
    for ticker_index, ticker in enumerate(tickers):
        for session_index in range(35 + ticker_index, len(sessions), 63):
            date = sessions[session_index]
            timing = ("BMO", "AMC", "INTRADAY")[(session_index + ticker_index) % 3]
            time_text = "08:00:00" if timing == "BMO" else "16:30:00"
            direction = 1.0 if (session_index // 63 + ticker_index) % 2 == 0 else -1.0
            rows.append({
                "ticker": ticker,
                "event_date": date,
                "session_timing": timing,
                "known_timestamp": f"{date.date().isoformat()}T{time_text}-04:00",
                "eps_surprise_pct": float(direction * 10 + rng.normal(0, 1)),
                "revenue_surprise_pct": float(direction * 5 + rng.normal(0, 0.5)),
                "guidance_score": float(direction * 0.8 + rng.normal(0, 0.1)),
                "call_sentiment_score": float(direction * 0.7 + rng.normal(0, 0.1)),
                "pre_earnings_runup_pct": float(rng.normal(0, 10)),
                "implied_move_pct": float(rng.uniform(2, 15)),
            })
    return pd.DataFrame(rows)


def event_signal_date(
    event: pd.Series | dict[str, Any],
    calendar: pd.DatetimeIndex,
    decision_cutoff: str,
) -> tuple[pd.Timestamp | None, str | None]:
    event_date = pd.Timestamp(event["event_date"]).normalize()
    event_index = int(calendar.searchsorted(event_date, side="left"))
    if event_index >= len(calendar):
        return None, None
    raw_timing = event.get("session_timing")
    timing_text = "" if pd.isna(raw_timing) else str(raw_timing).strip().upper()
    warning = None
    if timing_text not in ("BMO", "AMC", "INTRADAY"):
        warning = (
            f"{event.get('ticker', 'UNKNOWN')} {event_date.date()}: missing/unknown "
            "session_timing treated as AMC with one extra trading-day safety buffer."
        )
        timing_text = "UNKNOWN"
    if timing_text == "BMO":
        eligible_index = event_index
    elif timing_text in ("AMC", "INTRADAY"):
        eligible_index = event_index + (decision_cutoff == "pre_close")
    else:
        eligible_index = event_index + (2 if decision_cutoff == "pre_close" else 1)

    known = event.get("known_timestamp")
    if known is not None and not pd.isna(known) and str(known).strip():
        try:
            timestamp = pd.Timestamp(known)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid known_timestamp for {event.get('ticker')}: {known}") from exc
        timestamp = (
            timestamp.tz_localize(NEW_YORK)
            if timestamp.tzinfo is None else timestamp.tz_convert(NEW_YORK)
        )
        cutoff_time = dt.time(15, 59, 59) if decision_cutoff == "pre_close" \
            else dt.time(23, 59, 59)
        cutoff_times = pd.DatetimeIndex([
            pd.Timestamp(dt.datetime.combine(date.date(), cutoff_time, tzinfo=NEW_YORK))
            for date in calendar
        ])
        known_index = int(cutoff_times.searchsorted(timestamp, side="left"))
        eligible_index = max(eligible_index, known_index)
    if eligible_index >= len(calendar):
        return None, warning
    return pd.Timestamp(calendar[eligible_index]), warning


def make_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["Close"].astype(float)
    returns = close.pct_change(fill_method=None)
    result = pd.DataFrame(index=prices.index)
    for period in (5, 21, 63, 252):
        result[f"price_return_{period}"] = close.pct_change(period, fill_method=None)
    result["price_volatility_21"] = returns.rolling(21, min_periods=21).std()
    result["price_volatility_63"] = returns.rolling(63, min_periods=63).std()
    result["price_distance_sma_50"] = close / close.rolling(50, min_periods=50).mean() - 1
    result["price_distance_sma_200"] = close / close.rolling(200, min_periods=200).mean() - 1
    return result


def forward_event_label(
    prices: pd.DataFrame,
    execution_date: pd.Timestamp,
    horizon: int,
) -> tuple[float, pd.Timestamp] | tuple[float, pd.NaT]:
    """Label the horizon of close-to-close returns beginning on execution day."""
    close = prices["Close"].astype(float)
    execution_index = int(close.index.searchsorted(execution_date, side="left"))
    base_index = execution_index - 1
    end_index = base_index + horizon
    if base_index < 0 or end_index >= len(close):
        return float("nan"), pd.NaT
    base = float(close.iloc[base_index])
    future = float(close.iloc[end_index])
    if not np.isfinite(base) or base <= 0 or not np.isfinite(future):
        return float("nan"), pd.NaT
    return float(future / base - 1 > 0), pd.Timestamp(close.index[end_index])


def build_event_table(
    events: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    market_calendar: pd.DatetimeIndex,
    config: Config,
    run_warnings: list[str],
) -> pd.DataFrame:
    feature_cache = {ticker: make_price_features(frame) for ticker, frame in frames.items()}
    records: list[dict[str, Any]] = []
    for event_id, (_, event) in enumerate(events.iterrows()):
        ticker = str(event["ticker"]).upper()
        if ticker not in frames:
            run_warnings.append(f"Event ticker {ticker} is not in --tickers; event ignored.")
            continue
        signal_date, warning = event_signal_date(event, market_calendar, config.decision_cutoff)
        if warning:
            run_warnings.append(warning)
            LOGGER.warning("%s", warning)
        if signal_date is None or signal_date < pd.Timestamp(config.start):
            continue
        if signal_date > pd.Timestamp(config.end):
            continue
        signal_index = int(market_calendar.searchsorted(signal_date))
        execution_index = signal_index + 1 + config.lag
        execution_date = (
            pd.Timestamp(market_calendar[execution_index])
            if execution_index < len(market_calendar) else pd.NaT
        )
        asof_index = signal_index if config.decision_cutoff == "after_close" else signal_index - 1
        asof_date = pd.Timestamp(market_calendar[asof_index]) if asof_index >= 0 else pd.NaT
        row: dict[str, Any] = {
            "event_id": event_id,
            "ticker": ticker,
            "event_date": pd.Timestamp(event["event_date"]),
            "session_timing": str(event.get("session_timing", "UNKNOWN")),
            "signal_date": signal_date,
            "price_asof_date": asof_date,
            "execution_date": execution_date,
        }
        for factor in EVENT_FACTORS:
            row[factor] = event.get(factor, np.nan)
        price_features = feature_cache[ticker]
        if pd.isna(asof_date):
            row.update({name: np.nan for name in PRICE_FEATURES})
        else:
            price_index = int(price_features.index.searchsorted(asof_date, side="right")) - 1
            snapshot = (
                price_features.iloc[price_index]
                if price_index >= 0 else pd.Series(dtype=float)
            )
            row.update({name: snapshot.get(name, np.nan) for name in PRICE_FEATURES})
        row["rule_score"] = rule_score(row)
        if pd.isna(execution_date):
            label, label_end = float("nan"), pd.NaT
        else:
            label, label_end = forward_event_label(
                frames[ticker], pd.Timestamp(execution_date), config.horizon
            )
        row["label"] = label
        row["label_end"] = label_end
        records.append(row)
    return pd.DataFrame(records)


def rule_score(event: pd.Series | dict[str, Any]) -> float:
    """Weighted, missing-safe score; EPS/revenue are clipped after scaling by ten percent."""
    weighted_sum = 0.0
    available_weight = 0.0
    for name, weight in RULE_WEIGHTS.items():
        value = event.get(name)
        if value is None or pd.isna(value):
            continue
        numeric = float(value)
        normalized = float(np.clip(numeric / 10.0, -1.0, 1.0)) \
            if name in ("eps_surprise_pct", "revenue_surprise_pct") \
            else float(np.clip(numeric, -1.0, 1.0))
        weighted_sum += normalized * weight
        available_weight += weight
    return weighted_sum / available_weight if available_weight else 0.0


def rule_action(score: float, has_factors: bool) -> str:
    if not has_factors:
        return "none"
    if score >= RULE_ENTRY_SCORE:
        return "entry"
    if score < 0:
        return "exit"
    return "none"


def walk_forward_windows(
    start: pd.Timestamp, end: pd.Timestamp, train_years: int, test_months: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    window_start = start + pd.DateOffset(years=train_years)
    windows = []
    while window_start < end:
        window_end = min(window_start + pd.DateOffset(months=test_months), end)
        windows.append((window_start, window_end))
        window_start = window_end
    return windows


def purged_training_mask(
    events: pd.DataFrame, test_start: pd.Timestamp, data_start: pd.Timestamp
) -> pd.Series:
    return (
        events["label"].notna()
        & events["label_end"].notna()
        & (events["signal_date"] >= data_start)
        & (events["signal_date"] < test_start)
        & (events["label_end"] < test_start)
    )


def make_classifier(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(alpha=1.0, max_iter=1000, random_state=seed)),
    ])


def fit_walk_forward_ml(
    events: pd.DataFrame,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    config: Config,
    run_warnings: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    predictions: list[pd.DataFrame] = []
    fold_records = []
    for fold_number, (test_start, test_end) in enumerate(windows, start=1):
        train = events.loc[purged_training_mask(
            events, test_start, pd.Timestamp(config.start)
        )]
        test = events.loc[
            (events["signal_date"] >= test_start) & (events["signal_date"] < test_end)
        ]
        if test.empty:
            continue
        if train.empty or train["label"].nunique() < 2:
            warning = (
                f"Fold {fold_number}: Earnings-ML skipped; resolved training events "
                f"={len(train)}, classes={train['label'].nunique()}."
            )
            run_warnings.append(warning)
            LOGGER.warning("%s", warning)
            continue
        model = make_classifier(config.seed)
        model.fit(train[list(MODEL_FEATURES)], train["label"].astype(int))
        probabilities = model.predict_proba(test[list(MODEL_FEATURES)])[:, 1]
        predictions.append(pd.DataFrame({
            "event_id": test["event_id"].to_numpy(),
            "probability_up": probabilities,
            "fold": fold_number,
        }))
        labelled = test["label"].notna()
        record: dict[str, Any] = {
            "fold": fold_number,
            "train_start": train["signal_date"].min().date().isoformat(),
            "train_end": train["signal_date"].max().date().isoformat(),
            "test_start": test_start.date().isoformat(),
            "test_end": (test_end - pd.Timedelta(days=1)).date().isoformat(),
            "train_events": int(len(train)),
            "test_events": int(len(test)),
            "train_up_rate": float(train["label"].mean()),
            "test_labelled_events": int(labelled.sum()),
        }
        if labelled.any():
            y_true = test.loc[labelled, "label"].astype(int)
            y_pred = probabilities[labelled.to_numpy()]
            record["accuracy"] = float(accuracy_score(y_true, y_pred >= 0.5))
            record["roc_auc"] = (
                float(roc_auc_score(y_true, y_pred))
                if y_true.nunique() == 2 else None
            )
        fold_records.append(record)
        LOGGER.info(
            "Fold %d: train events=%d through %s; test events=%d (%s..%s)",
            fold_number, len(train), record["train_end"], len(test),
            test_start.date(), (test_end - pd.Timedelta(days=1)).date(),
        )
    prediction_frame = (
        pd.concat(predictions, ignore_index=True)
        if predictions else pd.DataFrame(columns=["event_id", "probability_up", "fold"])
    )
    return prediction_frame, fold_records


def execution_date_for_signal(
    signal_date: pd.Timestamp, calendar: pd.DatetimeIndex, lag: int
) -> pd.Timestamp | None:
    index = int(calendar.searchsorted(pd.Timestamp(signal_date), side="left"))
    execution_index = index + 1 + lag
    return (
        pd.Timestamp(calendar[execution_index])
        if execution_index < len(calendar) else None
    )


def actions_for_events(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    calendar: pd.DatetimeIndex,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    probability_by_id = (
        predictions.set_index("event_id")["probability_up"]
        if not predictions.empty else pd.Series(dtype=float)
    )
    decisions = events.loc[
        (events["signal_date"] >= evaluation_start)
        & (events["signal_date"] < evaluation_end)
    ].copy()
    rule_rows = []
    ml_rows = []
    for _, event in decisions.iterrows():
        execution_date = execution_date_for_signal(
            pd.Timestamp(event["signal_date"]), calendar, config.lag
        )
        if execution_date is None:
            continue
        has_factors = any(pd.notna(event.get(name)) for name in RULE_WEIGHTS)
        action = rule_action(float(event["rule_score"]), has_factors)
        common = {
            "event_id": int(event["event_id"]),
            "ticker": event["ticker"],
            "event_date": event["event_date"],
            "signal_date": event["signal_date"],
            "execution_date": execution_date,
            "rule_score": float(event["rule_score"]),
        }
        rule_rows.append({**common, "action": action})
        probability = probability_by_id.get(int(event["event_id"]), np.nan)
        if pd.isna(probability):
            ml_action = "none"
        elif probability > ML_ENTRY_PROBABILITY:
            ml_action = "entry"
        elif probability < ML_EXIT_PROBABILITY:
            ml_action = "exit"
        else:
            ml_action = "none"
        ml_rows.append({
            **common,
            "action": ml_action,
            "probability_up": float(probability) if pd.notna(probability) else np.nan,
        })
    return pd.DataFrame(rule_rows), pd.DataFrame(ml_rows)


def simulate_strategy(
    strategy: str,
    calendar: pd.DatetimeIndex,
    return_panel: pd.DataFrame,
    tickers: tuple[str, ...],
    actions: pd.DataFrame,
    evaluation_start: pd.Timestamp,
    max_hold_days: int,
    cost_bps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the same daily portfolio and turnover-cost engine for all strategies."""
    by_execution: dict[pd.Timestamp, dict[str, list[str]]] = {}
    by_signal: dict[pd.Timestamp, list[str]] = {}
    if not actions.empty:
        for _, row in actions.iterrows():
            action = str(row["action"])
            signal_date = pd.Timestamp(row["signal_date"])
            execution_date = pd.Timestamp(row["execution_date"])
            if action not in ("entry", "exit"):
                continue
            by_execution.setdefault(execution_date, {}).setdefault(
                str(row["ticker"]), []
            ).append(action)
            by_signal.setdefault(signal_date, []).append(
                f"{row['ticker']}:{action}"
            )
    return_values = return_panel.reindex(index=calendar, columns=tickers).fillna(0).to_numpy()
    weight_values = np.zeros((len(calendar), len(tickers)))
    ticker_index = {ticker: index for index, ticker in enumerate(tickers)}
    daily_rows = []
    active: dict[str, int] = {}
    prior_weights = np.zeros(len(tickers))
    for day_index, date in enumerate(calendar):
        signals_today = by_signal.get(pd.Timestamp(date), [])
        entered: list[str] = []
        exited: list[str] = []
        expired: list[str] = []
        if date >= evaluation_start:
            if strategy == "Buy-and-Hold":
                active = {ticker: 0 for ticker in tickers}
            elif strategy == "Earnings-Rule" or strategy == "Earnings-ML":
                for ticker in list(active):
                    if active[ticker] >= max_hold_days:
                        active.pop(ticker)
                        expired.append(ticker)
                for ticker, ticker_actions in by_execution.get(pd.Timestamp(date), {}).items():
                    if "exit" in ticker_actions:
                        if ticker in active:
                            active.pop(ticker)
                            exited.append(ticker)
                    elif "entry" in ticker_actions and ticker not in active:
                        active[ticker] = 0
                        entered.append(ticker)
        current = np.zeros(len(tickers))
        for ticker in active:
            current[ticker_index[ticker]] = 1.0 / len(tickers)
        weight_values[day_index] = current
        daily_turnover = float(np.abs(current - prior_weights).sum())
        daily_cost = daily_turnover * cost_bps / 10_000.0
        daily_gross = float(np.dot(current, return_values[day_index]))
        daily_net = daily_gross - daily_cost
        prior_weights = current
        if active:
            for ticker in list(active):
                active[ticker] += 1
        cash_weight = max(0.0, 1.0 - float(current.sum()))
        daily_rows.append({
            "date": date,
            "strategy": strategy,
            "in_evaluation": bool(date >= evaluation_start),
            "event_signals": json.dumps(signals_today),
            "entries_executed": json.dumps(entered),
            "exits_executed": json.dumps(exited),
            "max_hold_exits": json.dumps(expired),
            "active_tickers": json.dumps(list(active)),
            "weights_json": json.dumps({
                ticker: float(current[ticker_index[ticker]]) for ticker in tickers
            }),
            "cash_weight": cash_weight,
            "gross_return": daily_gross,
            "turnover": daily_turnover,
            "cost": daily_cost,
            "net_return": daily_net,
        })
    daily = pd.DataFrame(daily_rows)
    weights = pd.DataFrame(weight_values, index=calendar, columns=tickers)
    positions = (
        weights.rename_axis(index="date", columns="ticker")
        .stack().rename("weight").reset_index()
    )
    positions.insert(1, "strategy", strategy)
    return daily, positions


def portfolio_metrics(
    daily: pd.DataFrame,
    positions: pd.DataFrame,
    evaluation_start: pd.Timestamp,
) -> dict[str, float]:
    period = daily.loc[daily["date"] >= evaluation_start].copy()
    values = period["net_return"].astype(float)
    if values.empty:
        return {}
    equity = (1 + values).cumprod()
    years = max((period["date"].iloc[-1] - period["date"].iloc[0]).days / 365.25,
                1 / ANNUALIZATION)
    downside = np.minimum(values.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * math.sqrt(ANNUALIZATION))
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    strategy_positions = positions.loc[positions["date"] >= evaluation_start]
    weight_sums = strategy_positions.groupby("date")["weight"].sum().reindex(period["date"])
    active_share = float((weight_sums > 0).mean())
    return {
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0,
        "annualized_volatility": float(std * math.sqrt(ANNUALIZATION)),
        "sharpe": float(values.mean() / std * math.sqrt(ANNUALIZATION)) if std else 0.0,
        "sortino": float(values.mean() * ANNUALIZATION / downside_dev)
        if downside_dev else 0.0,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "average_invested_fraction": float(weight_sums.mean()),
        "active_earnings_trade_day_share": active_share,
        "hit_rate": float((values > 0).mean()),
        "annual_turnover": float(period["turnover"].sum() * ANNUALIZATION / len(period)),
        "total_cost_drag": float(period["cost"].sum()),
    }


def cost_sensitivity(
    daily_by_strategy: dict[str, pd.DataFrame],
    evaluation_start: pd.Timestamp,
) -> list[dict[str, Any]]:
    rows = []
    for bps in (0.0, 10.0, 25.0, 50.0):
        for strategy, daily in daily_by_strategy.items():
            sample = daily.loc[daily["date"] >= evaluation_start].copy()
            sample["net_return"] = sample["gross_return"] - sample["turnover"] * bps / 10_000
            equity = (1 + sample["net_return"]).cumprod()
            years = max(
                (sample["date"].iloc[-1] - sample["date"].iloc[0]).days / 365.25,
                1 / ANNUALIZATION,
            )
            std = float(sample["net_return"].std(ddof=1)) if len(sample) > 1 else 0.0
            rows.append({
                "cost_bps": bps,
                "strategy": strategy,
                "cagr": float(equity.iloc[-1] ** (1 / years) - 1),
                "sharpe": float(sample["net_return"].mean() / std * math.sqrt(ANNUALIZATION))
                if std else 0.0,
                "total_cost_drag": float((sample["turnover"] * bps / 10_000).sum()),
            })
    return rows


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "yfinance", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def report_lines(
    config: dict[str, Any],
    event_summary: dict[str, Any],
    metrics: dict[str, dict[str, float]],
    sensitivity: list[dict[str, Any]],
    warnings_list: list[str],
    trial_number: int,
) -> list[str]:
    lines = [
        f"TRIAL #{trial_number}",
        "EARNINGS EVENT SIMULATION - HISTORICAL RESEARCH ONLY",
        "Config:",
        *[f"  {key}: {value}" for key, value in config.items()],
        "Event/data summary:",
        *[f"  {key}: {value}" for key, value in event_summary.items()],
        "Strategy rules:",
        "Rule score: EPS .35, revenue .25, guidance .25, sentiment .15; available",
        "factor weights are renormalized. EPS/revenue scale by 10%, then clip to [-1,1].",
        "Rule enters at score >= 0.25, exits below zero; otherwise holds to max-hold.",
        "ML: past-event logistic regression; enter P(up) > 0.55, exit below 0.45.",
        "Execution: signal date + 1 + lag trading sessions; flat cash earns zero.",
        "Strategy metrics (net of costs):",
        "Strategy | CAGR | Volatility | Sharpe | Sortino | MaxDD | Avg invested",
        "         | active-day share | hit rate | turnover/year | total cost",
    ]
    for strategy, values in metrics.items():
        lines.append(
            f"{strategy} | CAGR {values['cagr']:.3f} | Vol {values['annualized_volatility']:.3f} "
            f"| Sharpe {values['sharpe']:.3f} | Sortino {values['sortino']:.3f} "
            f"| DD {values['max_drawdown']:.3f}"
        )
        lines.append(
            f"  invested {values['average_invested_fraction']:.1%} | "
            f"active days {values['active_earnings_trade_day_share']:.1%} | "
            f"hit {values['hit_rate']:.1%} | turnover {values['annual_turnover']:.2f} | "
            f"cost {values['total_cost_drag']:.4f}"
        )
    lines.append("Cost sensitivity (CAGR / Sharpe / cost drag):")
    lines.extend(
        f"  {row['strategy']} @ {row['cost_bps']:g} bps: {row['cagr']:.3f} / "
        f"{row['sharpe']:.3f} / {row['total_cost_drag']:.4f}"
        for row in sensitivity
    )
    lines.append("Warnings:")
    lines.extend(compact_warnings(warnings_list) or ["None."])
    lines.extend(["LIMITATIONS:", *LIMITATIONS])
    wrapped = [
        part
        for line in lines
        for part in (textwrap_wrap(line, 96) or [""])
    ]
    if len(wrapped) > 160:
        raise RuntimeError(f"paste_me.txt exceeds 160 lines ({len(wrapped)}).")
    if any(len(line) >= 100 for line in wrapped):
        raise RuntimeError("paste_me.txt contains a line at or above 100 characters.")
    return wrapped


def compact_warnings(warnings_list: list[str]) -> list[str]:
    summaries: dict[str, int] = {}
    details = []
    for warning in warnings_list:
        if "missing/unknown session_timing" in warning:
            summaries["unknown session timing"] = summaries.get("unknown session timing", 0) + 1
        elif warning.startswith("Event ticker ") and "is not in --tickers" in warning:
            summaries["events for unconfigured tickers"] = (
                summaries.get("events for unconfigured tickers", 0) + 1
            )
        elif warning not in details:
            details.append(warning)
    summary_lines = [
        f"{count} {name}; detailed dates are in run.log."
        for name, count in summaries.items()
    ]
    return summary_lines + details


def textwrap_wrap(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    output: list[str] = []
    current = ""
    for word in words:
        while len(word) > width:
            if current:
                output.append(current)
                current = ""
            output.append(word[:width])
            word = word[width:]
        if not current:
            current = word
        elif len(current) + len(word) + 1 <= width:
            current += " " + word
        else:
            output.append(current)
            current = word
    if current:
        output.append(current)
    return output


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_selftest() -> None:
    calendar = pd.bdate_range("2020-01-02", periods=80)
    day = calendar[20]
    bmo = pd.Series({
        "ticker": "TEST", "event_date": day, "session_timing": "BMO",
        "known_timestamp": f"{day.date()}T08:00:00-05:00",
    })
    amc = bmo.copy()
    amc["session_timing"] = "AMC"
    bmo_date, _ = event_signal_date(bmo, calendar, "pre_close")
    amc_date, _ = event_signal_date(amc, calendar, "pre_close")
    assert bmo_date == day
    assert amc_date == calendar[21]
    assert bmo_date >= day
    assert amc_date > day
    after_close_amc, _ = event_signal_date(amc, calendar, "after_close")
    assert after_close_amc == day
    assert execution_date_for_signal(day, calendar, 1) == calendar[22]
    unknown = bmo.copy()
    unknown["session_timing"] = None
    unknown_date, warning = event_signal_date(unknown, calendar, "pre_close")
    assert unknown_date == calendar[22] and warning is not None
    late = bmo.copy()
    late["known_timestamp"] = f"{calendar[25].date()}T17:00:00-05:00"
    late_date, _ = event_signal_date(late, calendar, "pre_close")
    assert late_date == calendar[26]
    dst_calendar = pd.bdate_range("2020-03-06", "2020-03-12")
    dst_day = pd.Timestamp("2020-03-09")
    dst_known = pd.Series({
        "ticker": "TEST", "event_date": dst_day, "session_timing": "BMO",
        "known_timestamp": "2020-03-09T16:30:00-04:00",
    })
    dst_signal, _ = event_signal_date(dst_known, dst_calendar, "pre_close")
    assert dst_signal == pd.Timestamp("2020-03-10")
    strong_event = {
        "eps_surprise_pct": 10.0,
        "revenue_surprise_pct": 5.0,
        "guidance_score": 0.8,
        "call_sentiment_score": 0.7,
    }
    assert rule_action(rule_score(strong_event), True) == "entry"
    assert rule_action(rule_score({}), False) == "none"

    sample_events = pd.DataFrame({
        "signal_date": [calendar[10], calendar[15], calendar[25]],
        "label": [1.0, 0.0, 1.0],
        "label_end": [calendar[14], calendar[19], calendar[30]],
    })
    train_mask = purged_training_mask(sample_events, calendar[20], calendar[0])
    train = sample_events.loc[train_mask]
    assert len(train) == 2 and (train["label_end"] < calendar[20]).all()

    tickers = ("TEST",)
    returns = pd.DataFrame({"TEST": np.linspace(-0.02, 0.02, len(calendar))},
                           index=calendar)
    evaluation_start = calendar[0]
    no_actions = pd.DataFrame(columns=[
        "ticker", "signal_date", "execution_date", "action",
    ])
    baseline_daily, _ = simulate_strategy(
        "Earnings-Rule", calendar, returns, tickers, no_actions,
        evaluation_start, 5, 10.0,
    )
    signal_date = calendar[30]
    execution_date = execution_date_for_signal(signal_date, calendar, 1)
    event_actions = pd.DataFrame([{
        "ticker": "TEST", "signal_date": signal_date,
        "execution_date": execution_date, "action": "entry",
    }])
    changed_daily, changed_positions = simulate_strategy(
        "Earnings-Rule", calendar, returns, tickers, event_actions,
        evaluation_start, 5, 10.0,
    )
    execute_index = calendar.get_loc(execution_date)
    np.testing.assert_allclose(
        baseline_daily["net_return"].iloc[:execute_index],
        changed_daily["net_return"].iloc[:execute_index],
        rtol=0.0, atol=1e-14,
    )
    assert changed_positions.loc[
        (changed_positions["date"] == execution_date), "weight"
    ].iloc[0] == 1.0

    assert changed_daily.loc[0, "turnover"] == 0.0
    assert changed_daily.loc[execute_index, "turnover"] == 1.0
    assert changed_daily.loc[execute_index, "cost"] == 0.001
    assert changed_daily.loc[execute_index + 1, "turnover"] == 0.0
    assert changed_daily.loc[execute_index + 1, "cost"] == 0.0
    assert changed_daily.loc[execute_index + 5, "turnover"] == 1.0
    assert changed_daily.loc[execute_index + 5, "cost"] == 0.001

    with tempfile.TemporaryDirectory() as temp_dir:
        config = {"tickers": "TEST", "decision_cutoff": "pre_close"}
        sample_metrics = {
            "Cash / Flat": {
                "cagr": 0.0, "annualized_volatility": 0.0, "sharpe": 0.0,
                "sortino": 0.0, "max_drawdown": 0.0, "average_invested_fraction": 0.0,
                "active_earnings_trade_day_share": 0.0, "hit_rate": 0.0,
                "annual_turnover": 0.0, "total_cost_drag": 0.0,
            },
        }
        lines = report_lines(
            config, {"events": 2}, sample_metrics, [], [], 1
        )
        report_path = Path(temp_dir) / "paste_me.txt"
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved = report_path.read_text(encoding="utf-8").splitlines()
        assert len(saved) <= 160 and all(len(line) < 100 for line in saved)
        assert saved[0] == "TRIAL #1"
    print("Selftest passed: event gates, timestamps, purge, execution, costs, and report.")


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    if config.selftest:
        run_selftest()
        return 0
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_root = Path(config.out_dir)
    run_dir = out_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(run_dir)
    config_dict = asdict(config)
    config_dict["tickers"] = list(config.tickers)
    config_dict["timestamp"] = timestamp
    write_json(run_dir / "config.json", config_dict)
    LOGGER.info("Python/package versions: %s", package_versions())
    LOGGER.info("Full configuration: %s; seed=%d", config_dict, config.seed)
    run_warnings: list[str] = []
    try:
        if config.use_synthetic_events:
            run_warnings.append(
                "SYNTHETIC EVENT FACTORS: placeholder fixture; not historical observations."
            )
            LOGGER.warning(
                "SYNTHETIC EVENT FACTORS ENABLED: results are placeholders, not evidence."
            )
            event_frame = make_synthetic_events(
                config.tickers, config.start, config.end, config.seed
            )
            event_source = "synthetic fixture (explicitly requested)"
        else:
            event_path = (
                Path(config.events_file)
                if config.events_file
                else Path(config.out_dir) / "sample_events.csv"
            )
            event_frame = load_events(event_path)
            event_source = str(event_path.resolve())
        input_event_count = len(event_frame)
        start_stamp = pd.Timestamp(config.start)
        end_stamp = pd.Timestamp(config.end)
        outside_tickers = sorted(set(event_frame["ticker"]) - set(config.tickers))
        if outside_tickers:
            warning = f"Events for unconfigured tickers ignored: {', '.join(outside_tickers)}."
            run_warnings.append(warning)
            LOGGER.warning("%s", warning)
        after_end = int((event_frame["event_date"] > end_stamp).sum())
        if after_end:
            warning = f"Ignored {after_end} event(s) after --end."
            run_warnings.append(warning)
            LOGGER.warning("%s", warning)
        event_frame = event_frame.loc[
            event_frame["ticker"].isin(config.tickers)
            & (event_frame["event_date"] <= end_stamp)
        ].reset_index(drop=True)
        if event_frame.empty:
            raise RuntimeError("No matching earnings events remain for configured tickers/dates.")
        LOGGER.info(
            "Loaded %d input events; %d match configured tickers/date range from %s",
            input_event_count, len(event_frame), event_source,
        )

        started = time.perf_counter()
        price_start = (start_stamp - pd.Timedelta(days=370)).date().isoformat()
        price_end = (end_stamp + pd.Timedelta(days=1)).date().isoformat()
        cache_dir = out_root / "cache"
        frames = {
            ticker: download_prices(
                ticker, price_start, price_end, cache_dir, config.no_cache
            )
            for ticker in config.tickers
        }
        market_calendar = pd.DatetimeIndex(
            sorted(set().union(*(set(frame.index) for frame in frames.values())))
        )
        if market_calendar.empty:
            raise RuntimeError("No market sessions were downloaded.")
        price_summary = []
        for ticker, frame in frames.items():
            close_returns = frame["Close"].pct_change(fill_method=None).dropna()
            missing_sessions = max(
                0, len(pd.bdate_range(frame.index.min(), frame.index.max())) - len(frame)
            )
            summary = {
                "ticker": ticker,
                "first_date": frame.index.min().date().isoformat(),
                "last_date": frame.index.max().date().isoformat(),
                "rows": int(len(frame)),
                "weekday_gaps_approx": int(missing_sessions),
                "zero_volume_days": int((frame["Volume"] == 0).sum())
                if "Volume" in frame else 0,
                "largest_daily_move": float(close_returns.abs().max())
                if not close_returns.empty else None,
            }
            price_summary.append(summary)
            LOGGER.info("Price summary: %s", summary)
        timed_stage("Price download and calendar construction", started)

        started = time.perf_counter()
        event_table = build_event_table(
            event_frame, frames, market_calendar, config, run_warnings
        )
        if event_table.empty:
            raise RuntimeError("No events have an eligible signal date in the requested period.")
        first_test_start = start_stamp + pd.DateOffset(years=config.train_years)
        if first_test_start >= end_stamp + pd.Timedelta(days=1):
            raise RuntimeError("No out-of-sample period remains after --train-years.")
        windows = walk_forward_windows(
            start_stamp, end_stamp + pd.Timedelta(days=1),
            config.train_years, config.test_months,
        )
        predictions, fold_records = fit_walk_forward_ml(
            event_table, windows, config, run_warnings
        )
        rule_actions, ml_actions = actions_for_events(
            event_table, predictions, first_test_start, end_stamp + pd.Timedelta(days=1),
            market_calendar, config,
        )
        timed_stage("Event gating, feature preparation, and walk-forward ML", started)

        started = time.perf_counter()
        sim_calendar = market_calendar[
            (market_calendar >= start_stamp) & (market_calendar <= end_stamp)
        ]
        if sim_calendar.empty:
            raise RuntimeError("No sessions fall between --start and --end.")
        return_panel = pd.DataFrame(index=sim_calendar)
        for ticker, frame in frames.items():
            return_panel[ticker] = frame["Close"].pct_change(fill_method=None).reindex(sim_calendar)
        return_panel = return_panel.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        flat_actions = pd.DataFrame(columns=[
            "ticker", "signal_date", "execution_date", "action",
        ])
        strategy_actions = {
            "Earnings-Rule": rule_actions,
            "Earnings-ML": ml_actions,
            "Buy-and-Hold": flat_actions,
            "Cash / Flat": flat_actions,
        }
        daily_by_strategy: dict[str, pd.DataFrame] = {}
        position_frames = []
        strategy_metrics: dict[str, dict[str, float]] = {}
        for strategy, actions in strategy_actions.items():
            daily, positions = simulate_strategy(
                strategy, sim_calendar, return_panel, config.tickers, actions,
                first_test_start, config.max_hold_days, config.cost_bps,
            )
            daily_by_strategy[strategy] = daily
            position_frames.append(positions)
            strategy_metrics[strategy] = portfolio_metrics(
                daily, positions, first_test_start
            )
        sensitivity = cost_sensitivity(daily_by_strategy, first_test_start)
        timed_stage("Daily simulation, costs, and performance metrics", started)

        event_summary = {
            "source": event_source,
            "input_events": int(input_event_count),
            "matching_events": int(len(event_frame)),
            "eligible_events": int(len(event_table)),
            "labelled_events": int(event_table["label"].notna().sum()),
            "synthetic": bool(config.use_synthetic_events),
            "evaluation_start": first_test_start.date().isoformat(),
            "evaluation_end": sim_calendar[-1].date().isoformat(),
            "decision_cutoff": config.decision_cutoff,
            "unknown_timing_events": int(
                event_table["session_timing"].astype(str).str.upper()
                .isin(["UNKNOWN", "NAN", "NONE", ""]).sum()
            ),
            "price_data": price_summary,
        }
        LOGGER.info("Event/data summary: %s", event_summary)
        for strategy, values in strategy_metrics.items():
            LOGGER.info("%s metrics: %s", strategy, values)

        pd.concat(daily_by_strategy.values(), ignore_index=True).to_csv(
            run_dir / "daily_trades.csv", index=False
        )
        pd.concat(position_frames, ignore_index=True).to_csv(
            run_dir / "positions.csv", index=False
        )
        metrics_payload = {
            "strategies": strategy_metrics,
            "cost_sensitivity": sensitivity,
            "walk_forward_folds": fold_records,
            "event_summary": event_summary,
            "warnings": run_warnings,
        }
        write_json(run_dir / "metrics.json", metrics_payload)
        report = report_lines(
            config_dict, event_summary, strategy_metrics,
            sensitivity, run_warnings, 1,
        )
        (run_dir / "paste_me.txt").write_text(
            "\n".join(report) + "\n", encoding="utf-8"
        )
        timed_stage("Saving artifacts and formatting report", started)
        report_path = (run_dir / "paste_me.txt").resolve()
        LOGGER.info("Run complete. Paste-ready report: %s", report_path)
        print(f"paste_me.txt: {report_path}")
    except Exception as exc:
        LOGGER.exception("Earnings simulation failed: %s", exc)
        raise
    finally:
        close_logging()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
