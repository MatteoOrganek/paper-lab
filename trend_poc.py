"""Historical, out-of-sample trend research harness; never connects to a broker.

Install dependencies with:
    python -m pip install numpy pandas scikit-learn yfinance

Optional:
    python -m pip install pyarrow
CSV caching is used, so pyarrow is not required.

Example:
    python trend_poc.py
    python trend_poc.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import logging
import math
import platform
import subprocess
import textwrap
import time
import warnings as py_warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_TICKERS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD")
FEATURE_COLUMNS = (
    "log_return_1", "log_return_5", "log_return_21", "log_return_63",
    "log_return_126", "log_return_252", "realized_vol_21",
    "realized_vol_63", "distance_sma_50", "distance_sma_200", "rsi_14",
)
KNOWN_LIMITATIONS = (
    "Yahoo data is unofficial and can contain errors.",
    "The ETF universe was chosen with hindsight.",
    "Costs are assumptions.",
    "Cash earns zero with --cash none; BIL/^IRX yields are approximate proxies.",
    "One run proves little, and every parameter change is another trial.",
)
ANNUALIZATION = 252
MIN_HISTORY_YEARS = 6
BOOTSTRAP_MEAN_BLOCK = 21
LOGGER = logging.getLogger("trend_poc")


@dataclass(frozen=True)
class Config:
    tickers: tuple[str, ...]
    start: str
    end: str
    horizon: int
    train_years: int
    test_months: int
    window: str
    lag: int
    enter: float
    exit: float
    enter_margin: float
    abs_thresholds: bool
    cost_bps: float
    cash: str
    seed: int
    n_placebo: int
    n_boot: int
    out_dir: str
    no_cache: bool
    selftest: bool


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Historical walk-forward trend research; no live trading."
    )
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--train-years", type=int, default=5)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--window", choices=("expanding", "rolling"), default="expanding")
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--enter", type=float, default=0.55, help="Absolute enter threshold")
    parser.add_argument("--exit", type=float, default=0.50, help="Absolute exit threshold")
    parser.add_argument("--enter-margin", type=float, default=0.02)
    parser.add_argument(
        "--abs-thresholds", action="store_true",
        help="Use --enter/--exit instead of fold-relative thresholds",
    )
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--cash", choices=("none", "bil"), default="bil")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-placebo", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.horizon < 1 or args.train_years < 1 or args.test_months < 1:
        parser.error("--horizon, --train-years, and --test-months must be positive")
    if args.lag < 0 or args.cost_bps < 0 or args.n_placebo < 0 or args.n_boot < 1:
        parser.error("--lag, --cost-bps, and --n-placebo must be nonnegative; --n-boot positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.abs_thresholds and not 0 <= args.exit <= args.enter <= 1:
        parser.error("probabilities must satisfy 0 <= --exit <= --enter <= 1")
    if not 0 <= args.enter_margin <= 1:
        parser.error("--enter-margin must be between 0 and 1")
    try:
        start = pd.Timestamp(args.start).date().isoformat()
        end = pd.Timestamp(args.end).date().isoformat()
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid --start or --end date: {exc}")
    if start >= end:
        parser.error("--start must be earlier than --end")
    return Config(
        tickers=tuple(dict.fromkeys(t.upper() for t in args.tickers)),
        start=start,
        end=end,
        horizon=args.horizon,
        train_years=args.train_years,
        test_months=args.test_months,
        window=args.window,
        lag=args.lag,
        enter=args.enter,
        exit=args.exit,
        enter_margin=args.enter_margin,
        abs_thresholds=args.abs_thresholds,
        cost_bps=args.cost_bps,
        cash=args.cash,
        seed=args.seed,
        n_placebo=args.n_placebo,
        n_boot=args.n_boot,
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


def timed_stage(name: str, started: float) -> None:
    LOGGER.info("%s completed in %.2f seconds", name, time.perf_counter() - started)


def normalize_download_columns(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    result: dict[str, pd.Series] = {}
    wanted = ("Open", "High", "Low", "Close", "Volume")
    if isinstance(data.columns, pd.MultiIndex):
        for field in wanted:
            matches = [
                column for column in data.columns
                if any(str(part).casefold() == field.casefold() for part in column)
            ]
            ticker_matches = [
                col for col in matches
                if any(str(part).upper() == ticker.upper() for part in col)
            ]
            match = (ticker_matches or matches)
            if match:
                result[field] = data[match[0]]
    else:
        by_name = {str(column).casefold(): column for column in data.columns}
        for field in wanted:
            if field.casefold() in by_name:
                result[field] = data[by_name[field.casefold()]]
    if "Close" not in result:
        raise RuntimeError(f"{ticker}: download has no Close column")
    frame = pd.DataFrame(result, index=data.index)
    index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.apply(pd.to_numeric, errors="coerce")


def download_ticker(ticker: str, config: Config, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{ticker}_{config.start}_{config.end}.csv"
    if cache_path.exists() and not config.no_cache:
        LOGGER.debug("%s: reading cache %s", ticker, cache_path)
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return normalize_download_columns(cached, ticker)
    LOGGER.info("%s: downloading daily adjusted OHLCV", ticker)
    try:
        raw = yf.download(
            ticker,
            start=config.start,
            end=config.end,
            auto_adjust=True,
            progress=False,
            actions=False,
            threads=False,
        )
    except Exception as exc:
        raise RuntimeError(f"{ticker}: Yahoo Finance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker}: Yahoo Finance returned no rows for the requested dates")
    frame = normalize_download_columns(raw, ticker)
    if frame.empty:
        raise RuntimeError(f"{ticker}: download contains no usable daily rows")
    frame.to_csv(cache_path, index_label="Date")
    return frame


def download_cash_returns(
    config: Config, cache_dir: Path, run_warnings: list[str]
) -> tuple[pd.Series, str]:
    if config.cash == "none":
        LOGGER.info("Cash return source: none (cash earns zero).")
        return pd.Series(dtype=float), "none"
    try:
        bil = download_ticker("BIL", config, cache_dir)
        cash_returns = bil["Close"].pct_change()
        LOGGER.info(
            "Cash return source: BIL (%s..%s, %d rows).",
            bil.index.min().date(), bil.index.max().date(), len(bil),
        )
        return cash_returns, "BIL"
    except RuntimeError as exc:
        warning = f"BIL cash data unavailable; using ^IRX daily yield: {exc}"
        LOGGER.warning("%s", warning)
        run_warnings.append(warning)
    irx = download_ticker("^IRX", config, cache_dir)
    if irx.empty:
        raise RuntimeError("Both BIL and ^IRX cash return sources are empty.")
    cash_returns = irx_to_daily_returns(irx)
    LOGGER.info(
        "Cash return source: ^IRX yield converted to daily (%s..%s, %d rows).",
        irx.index.min().date(), irx.index.max().date(), len(irx),
    )
    return cash_returns, "^IRX"


def irx_to_daily_returns(irx: pd.DataFrame) -> pd.Series:
    """Convert ^IRX's quoted annual percentage yield to a simple daily return."""
    return irx["Close"].astype(float) / 100.0 / ANNUALIZATION


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time indicators; every rolling operation is trailing."""
    close = prices["Close"].astype(float)
    log_close = np.log(close.where(close > 0))
    out = pd.DataFrame(index=prices.index)
    for period in (1, 5, 21, 63, 126, 252):
        out[f"log_return_{period}"] = log_close - log_close.shift(period)
    daily_returns = log_close.diff()
    out["realized_vol_21"] = daily_returns.rolling(21, min_periods=21).std()
    out["realized_vol_63"] = daily_returns.rolling(63, min_periods=63).std()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    out["distance_sma_50"] = 100 * (close / sma50 - 1)
    out["distance_sma_200"] = 100 * (close / sma200 - 1)
    changes = close.diff()
    gains = changes.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    losses = (-changes.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = gains / losses.replace(0, np.nan)
    out["rsi_14"] = 100 - 100 / (1 + relative_strength)
    out.loc[(losses == 0) & (gains > 0), "rsi_14"] = 100.0
    out.loc[(losses == 0) & (gains == 0), "rsi_14"] = 50.0
    if "Volume" in prices.columns and prices["Volume"].notna().any():
        volume_mean = prices["Volume"].astype(float).rolling(21, min_periods=21).mean()
        reference_mean = volume_mean.rolling(252, min_periods=252).mean()
        reference_std = volume_mean.rolling(252, min_periods=252).std()
        out["volume_z_21_252"] = (volume_mean - reference_mean) / reference_std.replace(0, np.nan)
    out["close"] = close
    out["return_252"] = close / close.shift(252) - 1
    out["above_sma_200"] = (close > sma200).astype(float).where(sma200.notna())
    return out


def build_panel(
    frames: dict[str, pd.DataFrame], horizon: int
) -> tuple[pd.DataFrame, list[str]]:
    pieces: list[pd.DataFrame] = []
    feature_columns = list(FEATURE_COLUMNS)
    if any("Volume" in frame.columns and frame["Volume"].notna().any()
           for frame in frames.values()):
        feature_columns.append("volume_z_21_252")
    for ticker, prices in frames.items():
        features = make_features(prices)
        features["ticker"] = ticker
        features["date"] = features.index
        future_close = prices["Close"].shift(-horizon)
        valid_label = future_close.notna() & prices["Close"].notna()
        features["label"] = ((future_close / prices["Close"] - 1) > 0).astype(float)
        features.loc[~valid_label, "label"] = np.nan
        features["label_end"] = pd.Series(prices.index, index=prices.index).shift(-horizon)
        if "volume_z_21_252" in feature_columns and "volume_z_21_252" in features:
            if prices["Volume"].notna().any():
                first_volume_feature = features["volume_z_21_252"].first_valid_index()
                if first_volume_feature is not None:
                    features = features.loc[first_volume_feature:]
        features = features.dropna(subset=list(FEATURE_COLUMNS))
        pieces.append(features.reset_index(drop=True))
    if not pieces:
        raise RuntimeError("No ticker data remains after feature warm-up.")
    panel = pd.concat(pieces, ignore_index=True).sort_values(["date", "ticker"])
    return panel.reset_index(drop=True), feature_columns


def walk_forward_windows(
    start: pd.Timestamp, end: pd.Timestamp, train_years: int, test_months: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    test_start = start + pd.DateOffset(years=train_years)
    windows = []
    while test_start < end:
        test_end = min(test_start + pd.DateOffset(months=test_months), end)
        windows.append((test_start, test_end))
        test_start = test_end
    return windows


def purged_training_mask(
    panel: pd.DataFrame, test_start: pd.Timestamp, cutoff: pd.Timestamp | None = None
) -> pd.Series:
    valid = panel["label"].notna() & (panel["date"] < test_start)
    valid &= panel["label_end"] < test_start
    if cutoff is not None:
        valid &= panel["date"] >= cutoff
    return valid


def make_models(seed: int) -> dict[str, Pipeline]:
    return {
        "ML-logit": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(alpha=10, max_iter=1000)),
        ]),
        "ML-gbm": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200,
                l2_regularization=1.0, random_state=seed,
            )),
        ]),
    }


def class_balance(labels: pd.Series) -> float:
    return float(labels.mean()) if len(labels) else float("nan")


def fit_predict_folds(
    panel: pd.DataFrame,
    feature_columns: list[str],
    config: Config,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    run_warnings: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    probability_frames = []
    fold_records: list[dict[str, Any]] = []
    for fold_number, (test_start, test_end) in enumerate(windows, start=1):
        cutoff = (
            test_start - pd.DateOffset(years=config.train_years)
            if config.window == "rolling" else None
        )
        train_mask = purged_training_mask(panel, test_start, cutoff)
        test_mask = (panel["date"] >= test_start) & (panel["date"] < test_end)
        train = panel.loc[train_mask]
        test = panel.loc[test_mask]
        labelled_test = test.loc[test["label"].notna()]
        if train.empty or test.empty:
            LOGGER.warning(
                "Fold %d skipped: train rows=%d, test rows=%d",
                fold_number, len(train), len(test),
            )
            continue
        if train["label"].nunique() < 2:
            raise RuntimeError(f"Fold {fold_number} training labels contain only one class.")
        model_proba: dict[str, np.ndarray] = {}
        base_rate = class_balance(train["label"])
        for model_name, model in make_models(config.seed).items():
            try:
                with py_warnings.catch_warnings(record=True) as caught:
                    py_warnings.simplefilter("always")
                    model.fit(train[feature_columns], train["label"].astype(int))
                    proba_all = model.predict_proba(test[feature_columns])[:, 1]
                for item in caught:
                    warning = f"{item.category.__name__}: {item.message}"
                    if warning not in run_warnings:
                        run_warnings.append(warning)
                    LOGGER.warning(
                        "Fold %d %s: %s", fold_number, model_name, warning
                    )
                labelled_positions = test["label"].notna().to_numpy()
                y_true = labelled_test["label"].astype(int).to_numpy()
                proba_labelled = proba_all[labelled_positions]
            except Exception as exc:
                raise RuntimeError(f"Fold {fold_number} {model_name} failed: {exc}") from exc
            if len(y_true):
                try:
                    auc = float(roc_auc_score(y_true, proba_labelled))
                except ValueError:
                    auc = float("nan")
                model_brier = float(brier_score_loss(y_true, proba_labelled))
                accuracy = float(accuracy_score(y_true, proba_labelled >= 0.5))
                base_brier = float(brier_score_loss(
                    y_true, np.full(len(y_true), base_rate)
                ))
                test_up_rate = class_balance(labelled_test["label"])
            else:
                auc = model_brier = accuracy = base_brier = test_up_rate = float("nan")
            record = {
                "row_type": "model",
                "fold": fold_number,
                "model": model_name,
                "train_start": train["date"].min().date().isoformat(),
                "train_end": train["date"].max().date().isoformat(),
                "test_start": test_start.date().isoformat(),
                "test_end": test["date"].max().date().isoformat(),
                "train_rows": len(train),
                "test_rows": len(labelled_test),
                "train_up_rate": base_rate,
                "test_up_rate": test_up_rate,
                "accuracy": accuracy,
                "roc_auc": auc,
                "brier": model_brier,
                "base_rate_brier": base_brier,
            }
            fold_records.append(record)
            model_proba[model_name] = proba_all
            test_start_log = test["date"].min().date().isoformat()
            test_end_log = test["date"].max().date().isoformat()
            if not len(y_true):
                LOGGER.info(
                    "Fold %d %s produced %d predictions for %s..%s; no labels yet.",
                    fold_number, model_name, len(test), test_start_log, test_end_log,
                )
                continue
            LOGGER.info(
                "Fold %d %s train %s..%s (%d; up %.3f), test %s..%s (%d; up %.3f): "
                "accuracy %.3f, AUC %s, Brier %.4f vs base %.4f",
                fold_number, model_name, record["train_start"], record["train_end"],
                len(train), base_rate, test_start_log, test_end_log,
                len(labelled_test), record["test_up_rate"], record["accuracy"],
                f"{auc:.3f}" if np.isfinite(auc) else "n/a",
                model_brier, record["base_rate_brier"],
            )
        for model_name, proba in model_proba.items():
            probability_frames.append(pd.DataFrame({
                "date": test["date"].to_numpy(),
                "ticker": test["ticker"].to_numpy(),
                "model": model_name,
                "probability": proba,
                "base_rate": base_rate,
                "fold": fold_number,
            }))
    probabilities = (
        pd.concat(probability_frames, ignore_index=True)
        if probability_frames else pd.DataFrame(
            columns=["date", "ticker", "model", "probability", "base_rate", "fold"]
        )
    )
    return probabilities, fold_records


def hysteresis_positions(
    probabilities: pd.DataFrame,
    enter_margin: float,
    absolute_thresholds: bool,
    absolute_enter: float,
    absolute_exit: float,
) -> pd.Series:
    result = pd.Series(index=probabilities.index, dtype=float)
    for _, group in probabilities.sort_values("date").groupby("ticker", sort=False):
        state = 0.0
        values = []
        for row in group.itertuples():
            if absolute_thresholds:
                enter = absolute_enter
                exit_threshold = absolute_exit
            else:
                enter = row.base_rate + enter_margin
                exit_threshold = row.base_rate
            if state == 0 and row.probability > enter:
                state = 1.0
            elif state == 1 and row.probability < exit_threshold:
                state = 0.0
            values.append(state)
        result.loc[group.index] = values
    return result


def make_signal_table(
    panel: pd.DataFrame,
    probabilities: pd.DataFrame,
    tickers: tuple[str, ...],
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    config: Config,
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    if not windows:
        raise RuntimeError("No walk-forward folds could be run.")
    first_oos = windows[0][0]
    oos_dates = pd.DatetimeIndex(
        panel.loc[panel["date"] >= first_oos, "date"].drop_duplicates().sort_values()
    )
    oos_mask = pd.Series(False, index=panel.index)
    for begin, finish in windows:
        oos_mask |= (panel["date"] >= begin) & (panel["date"] < finish)
    signals: dict[str, pd.DataFrame] = {}
    for model_name in ("ML-logit", "ML-gbm"):
        model_probs = probabilities.loc[probabilities["model"] == model_name].copy()
        model_probs["position"] = hysteresis_positions(
            model_probs, config.enter_margin, config.abs_thresholds,
            config.enter, config.exit,
        )
        signal = panel[["date", "ticker"]].copy()
        signal["position"] = 0.0
        if not model_probs.empty:
            lookup = model_probs.set_index(["date", "ticker"])["position"]
            keys = pd.MultiIndex.from_frame(signal[["date", "ticker"]])
            signal["position"] = lookup.reindex(keys).fillna(0).to_numpy()
        signal.loc[~oos_mask, "position"] = 0.0
        signals[model_name] = signal
    baseline_a = panel[["date", "ticker"]].copy()
    baseline_a["position"] = (panel["return_252"] > 0).astype(float)
    baseline_a.loc[~oos_mask, "position"] = 0.0
    signals["Baseline-A"] = baseline_a
    baseline_b = panel[["date", "ticker"]].copy()
    baseline_b["position"] = panel["above_sma_200"].fillna(0.0)
    baseline_b.loc[~oos_mask, "position"] = 0.0
    signals["Baseline-B"] = baseline_b
    buy_hold = panel[["date", "ticker"]].copy()
    buy_hold["position"] = 1.0
    buy_hold.loc[~oos_mask, "position"] = 0.0
    signals["Buy-and-hold"] = buy_hold
    for strategy, signal in signals.items():
        signals[strategy] = signal.loc[signal["ticker"].isin(tickers)].copy()
    return signals, oos_dates


def execute_signals(
    signal: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    tickers: tuple[str, ...],
    lag: int,
) -> pd.DataFrame:
    positions = pd.DataFrame(index=calendar, columns=tickers, dtype=float)
    for ticker in tickers:
        ticker_signals = signal.loc[signal["ticker"] == ticker].set_index("date")["position"]
        ticker_signals = ticker_signals[~ticker_signals.index.duplicated(keep="last")].sort_index()
        # A close-t signal earns the close-to-close return at t+1+lag, hence this shift.
        effective = apply_execution_lag(ticker_signals, lag).reindex(calendar).ffill().fillna(0.0)
        positions[ticker] = effective
    return positions


def apply_execution_lag(signals: pd.Series, lag: int) -> pd.Series:
    if lag < 0:
        raise ValueError("execution lag must be nonnegative")
    return signals.shift(1 + lag)


def turnover_series(weights: pd.DataFrame) -> pd.Series:
    previous = weights.shift(1).fillna(0.0)
    return (weights - previous).abs().sum(axis=1)


def portfolio_returns(
    positions: pd.DataFrame,
    return_panel: pd.DataFrame,
    cost_bps: float,
    n_tickers: int,
    cash_returns: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    weights = positions / n_tickers
    asset_returns = return_panel.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    if cash_returns is None:
        cash_returns = pd.Series(0.0, index=weights.index)
    aligned_cash = cash_returns.reindex(weights.index).fillna(0.0)
    cash_weight = (1.0 - weights.sum(axis=1)).clip(lower=0.0)
    gross = (weights * asset_returns).sum(axis=1) + cash_weight * aligned_cash
    turnover = turnover_series(weights)
    costs = turnover * cost_bps / 10_000.0
    return gross - costs, gross, turnover


def metrics(
    returns: pd.Series,
    turnover: pd.Series,
    weights: pd.DataFrame | None = None,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    values = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {key: float("nan") for key in (
            "cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown",
            "avg_invested", "fully_invested_share", "excess_sharpe",
            "annual_turnover", "total_cost_drag", "hit_rate",
            "beta_vs_buy_hold", "annualized_alpha_vs_buy_hold",
            "newey_west_alpha_t_10", "return_feb_mar_2020", "return_2022",
            "worst_20_day_return",
        )}
    equity = (1 + values).cumprod()
    years = max((values.index[-1] - values.index[0]).days / 365.25, 1 / ANNUALIZATION)
    vol = float(values.std(ddof=1) * math.sqrt(ANNUALIZATION)) if len(values) > 1 else 0.0
    downside = np.minimum(values.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * math.sqrt(ANNUALIZATION))
    mean = float(values.mean())
    sharpe = mean / (vol / math.sqrt(ANNUALIZATION)) * math.sqrt(ANNUALIZATION) if vol else 0.0
    sortino = mean * ANNUALIZATION / downside_dev \
        if downside_dev else 0.0
    invested = (
        weights.sum(axis=1).reindex(values.index).fillna(0.0)
        if weights is not None else pd.Series(0.0, index=values.index)
    )
    avg_invested = float(invested.mean())
    fully_invested_share = float((invested >= 0.99).mean())
    if cash_returns is None:
        aligned_cash = pd.Series(0.0, index=values.index)
    else:
        aligned_cash = cash_returns.reindex(values.index).fillna(0.0)
    excess = values - aligned_cash
    excess_std = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    excess_sharpe = (
        float(excess.mean() / excess_std * math.sqrt(ANNUALIZATION))
        if excess_std else 0.0
    )
    rolling_20 = (1 + values).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1
    feb_mar_2020 = values.loc[
        (values.index >= "2020-02-01") & (values.index <= "2020-03-31")
    ]
    year_2022 = values.loc[values.index.year == 2022]
    return {
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0,
        "annualized_volatility": vol,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "avg_invested": avg_invested,
        "fully_invested_share": fully_invested_share,
        "excess_sharpe": excess_sharpe,
        "annual_turnover": float(turnover.reindex(values.index).fillna(0).sum()
                                 * ANNUALIZATION / len(values)),
        "total_cost_drag": float(0.0),
        "hit_rate": float((values > 0).mean()),
        "return_feb_mar_2020": float((1 + feb_mar_2020).prod() - 1)
        if len(feb_mar_2020) else float("nan"),
        "return_2022": float((1 + year_2022).prod() - 1)
        if len(year_2022) else float("nan"),
        "worst_20_day_return": float(rolling_20.min())
        if rolling_20.notna().any() else float("nan"),
    }


def regression_metrics(
    strategy_returns: pd.Series, benchmark_returns: pd.Series, lags: int = 10
) -> dict[str, float]:
    aligned = pd.concat(
        [strategy_returns.rename("strategy"), benchmark_returns.rename("benchmark")],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) <= 2:
        return {
            "beta_vs_buy_hold": float("nan"),
            "annualized_alpha_vs_buy_hold": float("nan"),
            "newey_west_alpha_t_10": float("nan"),
        }
    y = aligned["strategy"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(aligned)), aligned["benchmark"].to_numpy()])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coefficients
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(y) - 1) + 1):
        weight = 1 - lag / (lags + 1)
        lagged_covariance = scores[lag:].T @ scores[:-lag]
        meat += weight * (lagged_covariance + lagged_covariance.T)
    bread = np.linalg.inv(design.T @ design)
    covariance = bread @ meat @ bread
    alpha_se = math.sqrt(max(float(covariance[0, 0]), 0.0))
    alpha = float(coefficients[0])
    return {
        "beta_vs_buy_hold": float(coefficients[1]),
        "annualized_alpha_vs_buy_hold": alpha * ANNUALIZATION,
        "newey_west_alpha_t_10": alpha / alpha_se if alpha_se else float("nan"),
    }


def calendar_year_table(net_returns: dict[str, pd.Series]) -> pd.DataFrame:
    years = sorted(set().union(*(series.index.year for series in net_returns.values())))
    table = pd.DataFrame(index=years)
    for strategy, series in net_returns.items():
        table[strategy] = [
            float((1 + series.loc[series.index.year == year]).prod() - 1)
            for year in years
        ]
    table.index.name = "year"
    return table


def stationary_bootstrap_indices(
    length: int, mean_block: int, rng: np.random.Generator
) -> np.ndarray:
    if length < 1:
        raise ValueError("bootstrap requires at least one observation")
    indices = np.empty(length, dtype=int)
    indices[0] = rng.integers(length)
    restart_probability = 1.0 / mean_block
    for i in range(1, length):
        if rng.random() < restart_probability:
            indices[i] = rng.integers(length)
        else:
            indices[i] = (indices[i - 1] + 1) % length
    return indices


def sharpe_difference(ml: np.ndarray, baseline: np.ndarray) -> float:
    def annual_sharpe(values: np.ndarray) -> float:
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        return float(values.mean() / std * math.sqrt(ANNUALIZATION)) if std else 0.0
    return annual_sharpe(ml) - annual_sharpe(baseline)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        return value.isoformat()
    return value


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def git_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, check=True, text=True, timeout=5,
        ).stdout.strip() or "unavailable"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "yfinance", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def compact_warning_lines(run_warnings: list[str]) -> list[str]:
    move_counts: dict[str, int] = {}
    other_warnings = []
    for warning in run_warnings:
        ticker, separator, detail = warning.partition(": ")
        if separator and "daily move exceeded 20%" in detail:
            move_counts[ticker] = move_counts.get(ticker, 0) + 1
        else:
            other_warnings.append(warning)
    lines = [
        f"{ticker}: {count} daily move(s) above 20%; dates are in run.log."
        for ticker, count in sorted(move_counts.items())
    ]
    return lines + other_warnings


def run_selftest() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2010-01-01", periods=900)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(dates)))),
                      index=dates)
    prices = pd.DataFrame({"Close": close, "Volume": rng.integers(1000, 10000, len(dates))},
                          index=dates)
    flat = normalize_download_columns(prices, "TEST")
    multi = prices.copy()
    multi.columns = pd.MultiIndex.from_product([multi.columns, ["TEST"]])
    pd.testing.assert_frame_equal(flat, normalize_download_columns(multi, "TEST"))
    full_features = make_features(prices)
    for index in rng.integers(400, len(dates) - 1, size=8):
        truncated_features = make_features(prices.iloc[:index + 1])
        np.testing.assert_allclose(
            full_features.iloc[index].to_numpy(dtype=float),
            truncated_features.iloc[-1].to_numpy(dtype=float),
            rtol=1e-12, atol=1e-12, equal_nan=True,
        )

    horizon = 5
    label_end = pd.Series(dates, index=dates).shift(-horizon)
    test_start = dates[500]
    sample = pd.DataFrame({
        "date": dates,
        "label": 1.0,
        "label_end": label_end.to_numpy(),
    })
    train_rows = sample.loc[purged_training_mask(sample, test_start)]
    assert (train_rows["label_end"] < test_start).all()
    assert not ((train_rows["date"] < test_start) &
                (train_rows["label_end"] >= test_start)).any()

    lag = 2
    signals = pd.Series([1, 0, 1, 1, 0, 0, 1, 0], index=dates[:8])
    effective = apply_execution_lag(signals, lag)
    for day in range(len(signals)):
        expected = signals.iloc[day - 1 - lag] if day - 1 - lag >= 0 else np.nan
        actual = effective.iloc[day]
        assert (pd.isna(expected) and pd.isna(actual)) or expected == actual
    changed_future = signals.copy()
    changed_future.iloc[5] = 1 - changed_future.iloc[5]
    assert apply_execution_lag(changed_future, lag).iloc[5] == effective.iloc[5]

    threshold_test = pd.DataFrame({
        "date": dates[:3],
        "ticker": "TEST",
        "probability": [0.61, 0.63, 0.59],
        "base_rate": [0.60, 0.60, 0.60],
    })
    relative_positions = hysteresis_positions(
        threshold_test, 0.02, False, 0.55, 0.50
    )
    assert relative_positions.tolist() == [0.0, 1.0, 0.0]
    absolute_positions = hysteresis_positions(
        threshold_test.assign(probability=[0.54, 0.56, 0.49]),
        0.02, True, 0.55, 0.50,
    )
    assert absolute_positions.tolist() == [0.0, 1.0, 0.0]

    flips = pd.DataFrame({"TEST": [1.0, 0.0, 1.0, 0.0]})
    turnover = turnover_series(flips)
    assert float(turnover.sum()) == 4.0
    assert math.isclose(float((turnover * 5 / 10_000).sum()), 0.002)
    sample_returns = pd.Series([0.01, -0.02, 0.005, -0.01], index=dates[:4])
    downside_dev = np.sqrt(np.mean(np.minimum(sample_returns.to_numpy(), 0) ** 2))
    expected_sortino = (
        sample_returns.mean() * ANNUALIZATION
        / (downside_dev * math.sqrt(ANNUALIZATION))
    )
    actual_sortino = metrics(
        sample_returns, pd.Series(0.0, index=sample_returns.index)
    )["sortino"]
    assert math.isclose(actual_sortino, expected_sortino)

    regression_dates = pd.bdate_range("2019-01-01", "2023-12-31")
    benchmark = rng.normal(0.0003, 0.01, len(regression_dates))
    strategy_returns = 0.0002 + 1.25 * benchmark + rng.normal(
        0.0, 0.001, len(regression_dates)
    )
    regression = regression_metrics(
        pd.Series(strategy_returns, index=regression_dates),
        pd.Series(benchmark, index=regression_dates),
    )
    expected_coefficients = np.linalg.lstsq(
        np.column_stack([np.ones(len(benchmark)), benchmark]),
        strategy_returns,
        rcond=None,
    )[0]
    assert math.isclose(regression["beta_vs_buy_hold"], 1.25, abs_tol=0.02)
    assert math.isclose(
        regression["annualized_alpha_vs_buy_hold"],
        expected_coefficients[0] * ANNUALIZATION,
    )
    assert np.isfinite(regression["newey_west_alpha_t_10"])

    stress_returns = pd.Series(0.001, index=regression_dates)
    stress_returns.loc["2020-02-20"] = -0.10
    stress_returns.loc["2022-05-10"] = -0.05
    stress_metrics = metrics(
        stress_returns, pd.Series(0.0, index=regression_dates),
        pd.DataFrame({"TEST": 1.0}, index=regression_dates),
    )
    period_2020 = stress_returns.loc["2020-02-01":"2020-03-31"]
    period_2022 = stress_returns.loc["2022"]
    assert math.isclose(
        stress_metrics["return_feb_mar_2020"], (1 + period_2020).prod() - 1
    )
    assert math.isclose(
        stress_metrics["return_2022"], (1 + period_2022).prod() - 1
    )
    assert math.isclose(stress_metrics["avg_invested"], 1.0)
    assert math.isclose(stress_metrics["fully_invested_share"], 1.0)
    assert math.isclose(stress_metrics["worst_20_day_return"], (1 - 0.10) * 1.001**19 - 1)
    assert math.isclose(
        float(irx_to_daily_returns(pd.DataFrame({"Close": [4.5]})).iloc[0]),
        4.5 / 100 / ANNUALIZATION,
    )
    assert compact_warning_lines([
        "TEST: daily move exceeded 20% on day 1: 21%",
        "TEST: daily move exceeded 20% on day 2: -22%",
    ]) == ["TEST: 2 daily move(s) above 20%; dates are in run.log."]

    timing_lag = 2
    calendar = dates[300:340]
    signal_day = 10
    signal_dates = calendar
    no_change = pd.DataFrame({
        "date": signal_dates, "ticker": "TEST", "position": 0.0,
    })
    changed = no_change.copy()
    changed.loc[signal_day, "position"] = 1.0
    synthetic_returns = prices["Close"].pct_change().reindex(calendar).fillna(0.0)
    synthetic_return_panel = synthetic_returns.to_frame("TEST")
    base_positions = execute_signals(no_change, calendar, ("TEST",), timing_lag)
    changed_positions = execute_signals(changed, calendar, ("TEST",), timing_lag)
    base_net = portfolio_returns(
        base_positions, synthetic_return_panel, 5.0, 1
    )[0]
    changed_net = portfolio_returns(
        changed_positions, synthetic_return_panel, 5.0, 1
    )[0]
    execution_index = signal_day + 1 + timing_lag
    np.testing.assert_allclose(
        base_net.iloc[:execution_index],
        changed_net.iloc[:execution_index],
        rtol=0.0,
        atol=1e-14,
    )
    print(
        "Selftest passed: feature causality, purge, relative thresholds, execution "
        "timing, costs, and Sortino."
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    if config.selftest:
        run_selftest()
        return 0
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_root = Path(config.out_dir)
    experiment_path = out_root / "experiments.csv"
    prior_trials = 0
    if experiment_path.exists():
        with experiment_path.open("r", newline="", encoding="utf-8") as file:
            prior_trials = sum(1 for _ in csv.DictReader(file))
    trial_number = prior_trials + 1
    run_dir = out_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(run_dir)
    config_dict = asdict(config)
    config_dict["tickers"] = list(config.tickers)
    config_dict["timestamp"] = timestamp
    json_dump(run_dir / "config.json", config_dict)
    LOGGER.info("Python/package versions: %s", package_versions())
    LOGGER.info("Full configuration: %s", config_dict)
    warnings: list[str] = []

    started = time.perf_counter()
    frames: dict[str, pd.DataFrame] = {}
    data_summaries: list[dict[str, Any]] = []
    cache_dir = out_root / "cache"
    for ticker in config.tickers:
        frame = download_ticker(ticker, config, cache_dir)
        if frame.empty:
            raise RuntimeError(f"{ticker}: no data after download or cache read")
        first_date, last_date = frame.index.min(), frame.index.max()
        years = (last_date - first_date).days / 365.25
        missing_days = max(0, len(pd.bdate_range(first_date, last_date)) - len(frame))
        volume = frame["Volume"] if "Volume" in frame else pd.Series(dtype=float)
        close_returns = frame["Close"].pct_change().dropna()
        top_moves = close_returns.abs().nlargest(5)
        summary = {
            "ticker": ticker,
            "first_date": first_date.date().isoformat(),
            "last_date": last_date.date().isoformat(),
            "rows": len(frame),
            "weekday_gaps_approx": int(missing_days),
            "zero_volume_days": int((volume == 0).sum()),
            "largest_single_day_move": float(close_returns.abs().max())
            if not close_returns.empty else None,
        }
        LOGGER.info("%s data summary: %s", ticker, summary)
        LOGGER.info(
            "%s top absolute daily moves: %s",
            ticker,
            [
                {"date": date.date().isoformat(),
                 "move_pct": float(close_returns.loc[date] * 100)}
                for date in top_moves.index
            ],
        )
        for date, daily_move in close_returns.loc[close_returns.abs() > 0.20].items():
            move = float(daily_move)
            warning = (
                f"{ticker}: daily move exceeded 20% on {date.date().isoformat()}: "
                f"{move:.1%}"
            )
            warnings.append(warning)
            LOGGER.warning("%s", warning)
        if years < MIN_HISTORY_YEARS:
            warning = f"{ticker}: dropped; only {years:.2f} years of history (<6)."
            warnings.append(warning)
            LOGGER.warning(warning)
            continue
        frames[ticker] = frame
        data_summaries.append(summary)
    if not frames:
        raise RuntimeError("No tickers have at least six years of downloaded history.")
    tickers = tuple(frames)
    cash_returns_raw, cash_source = download_cash_returns(config, cache_dir, warnings)
    timed_stage("Data download and validation", started)

    started = time.perf_counter()
    panel, feature_columns = build_panel(frames, config.horizon)
    windows = walk_forward_windows(
        pd.Timestamp(config.start), pd.Timestamp(config.end),
        config.train_years, config.test_months,
    )
    probabilities, fold_records = fit_predict_folds(
        panel, feature_columns, config, windows, warnings
    )
    timed_stage("Feature generation and walk-forward modeling", started)

    started = time.perf_counter()
    signals, calendar = make_signal_table(panel, probabilities, tickers, windows, config)
    returns_wide = pd.DataFrame(index=calendar)
    for ticker, frame in frames.items():
        daily_return = frame["Close"].pct_change()
        returns_wide[ticker] = daily_return.reindex(calendar)
    return_wide = returns_wide.fillna(0.0)
    cash_returns = cash_returns_raw.reindex(calendar).fillna(0.0)
    positions_by_strategy: dict[str, pd.DataFrame] = {}
    net_by_strategy: dict[str, pd.Series] = {}
    gross_by_strategy: dict[str, pd.Series] = {}
    turnovers: dict[str, pd.Series] = {}
    cost_series: dict[str, pd.Series] = {}
    strategy_metrics: dict[str, dict[str, float]] = {}
    for strategy, signal in signals.items():
        positions = execute_signals(signal, calendar, tickers, config.lag)
        positions_by_strategy[strategy] = positions
        net, gross, turnover = portfolio_returns(
            positions, return_wide, config.cost_bps, len(tickers), cash_returns
        )
        costs = turnover * config.cost_bps / 10_000.0
        net_by_strategy[strategy] = net
        gross_by_strategy[strategy] = gross
        turnovers[strategy] = turnover
        cost_series[strategy] = costs
        weights = positions / len(tickers)
        result = metrics(net, turnover, weights, cash_returns)
        result["total_cost_drag"] = float(costs.sum())
        strategy_metrics[strategy] = result
    for strategy, result in strategy_metrics.items():
        result.update(regression_metrics(
            net_by_strategy[strategy], net_by_strategy["Buy-and-hold"], lags=10
        ))
    cost_sensitivity = []
    for bps in (0.0, 5.0, 20.0, 50.0):
        for strategy in signals:
            net = gross_by_strategy[strategy] - turnovers[strategy] * bps / 10_000.0
            row = {"cost_bps": bps, "strategy": strategy}
            weights = positions_by_strategy[strategy] / len(tickers)
            row.update(metrics(net, turnovers[strategy], weights, cash_returns))
            row["total_cost_drag"] = float(turnovers[strategy].sum() * bps / 10_000.0)
            cost_sensitivity.append(row)
    year_table = calendar_year_table(net_by_strategy)

    fold_assignment: dict[pd.Timestamp, int] = {}
    for number, (begin, finish) in enumerate(windows, 1):
        for date in calendar[(calendar >= begin) & (calendar < finish)]:
            fold_assignment[date] = number
    fold_strategy_summary: dict[str, dict[str, float]] = {}
    per_fold_strategy_records: list[dict[str, Any]] = []
    for strategy, net in net_by_strategy.items():
        fold_sharpes = []
        for number in sorted(set(fold_assignment.values())):
            subset = net.loc[[fold_assignment.get(date) == number for date in net.index]]
            if len(subset) > 1 and subset.std(ddof=1) > 0:
                fold_sharpes.append(float(subset.mean() / subset.std(ddof=1)
                                          * math.sqrt(ANNUALIZATION)))
            elif len(subset):
                fold_sharpes.append(0.0)
            fold_sharpe = fold_sharpes[-1] if len(subset) else float("nan")
            per_fold_strategy_records.append({
                "row_type": "strategy_fold",
                "fold": number,
                "model": strategy,
                "observations": len(subset),
                "sharpe": fold_sharpe,
            })
        fold_strategy_summary[strategy] = {
            "mean_sharpe": float(np.mean(fold_sharpes)) if fold_sharpes else float("nan"),
            "std_sharpe": float(np.std(fold_sharpes, ddof=1)) if len(fold_sharpes) > 1 else 0.0,
            "share_positive": float(np.mean(np.asarray(fold_sharpes) > 0))
            if fold_sharpes else float("nan"),
            "folds": len(fold_sharpes),
        }
    for strategy, summary in strategy_metrics.items():
        LOGGER.info("%s metrics: %s", strategy, summary)

    rng = np.random.default_rng(config.seed)
    placebo_results: dict[str, dict[str, float]] = {}
    bootstrap_results: dict[str, dict[str, float]] = {}
    for strategy in ("ML-logit", "ML-gbm"):
        placebo_sharpes = []
        weights = positions_by_strategy[strategy].to_numpy() / len(tickers)
        costs = cost_series[strategy].to_numpy()
        if config.n_placebo and len(calendar) > 1:
            for _ in range(config.n_placebo):
                offset = int(rng.integers(1, len(calendar)))
                shifted_weights = np.roll(weights, offset, axis=0)
                shifted_costs = np.roll(costs, offset)
                cash_weight = np.maximum(1.0 - shifted_weights.sum(axis=1), 0.0)
                placebo_net = (
                    (shifted_weights * return_wide.to_numpy()).sum(axis=1)
                    + cash_weight * cash_returns.to_numpy()
                    - shifted_costs
                )
                placebo_sharpes.append(sharpe_difference(
                    placebo_net, np.zeros_like(placebo_net)
                ))
            real_sharpe = strategy_metrics[strategy]["sharpe"]
            percentile = 100 * (
                np.mean(np.asarray(placebo_sharpes) < real_sharpe)
                + 0.5 * np.mean(np.asarray(placebo_sharpes) == real_sharpe)
            )
        else:
            real_sharpe = strategy_metrics[strategy]["sharpe"]
            percentile = float("nan")
        placebo_results[strategy] = {
            "real_net_sharpe": float(real_sharpe),
            "placebo_percentile": float(percentile),
        }
        differences = np.empty(config.n_boot)
        ml_values = net_by_strategy[strategy].to_numpy()
        base_values = net_by_strategy["Baseline-A"].to_numpy()
        for draw in range(config.n_boot):
            indices = stationary_bootstrap_indices(
                len(calendar), BOOTSTRAP_MEAN_BLOCK, rng
            )
            differences[draw] = sharpe_difference(ml_values[indices], base_values[indices])
        bootstrap_results[strategy] = {
            "difference_ci_2_5": float(np.percentile(differences, 2.5)),
            "difference_ci_97_5": float(np.percentile(differences, 97.5)),
            "share_above_zero": float(np.mean(differences > 0)),
            "draws": config.n_boot,
        }

    fold_csv_records = fold_records.copy() + per_fold_strategy_records
    for strategy, summary in fold_strategy_summary.items():
        fold_csv_records.append({
            "row_type": "strategy_fold_summary", "fold": "all",
            "model": strategy, **summary,
        })
    pd.DataFrame(fold_csv_records).to_csv(run_dir / "fold_metrics.csv", index=False)
    equity = pd.DataFrame(index=calendar)
    for strategy, net in net_by_strategy.items():
        equity[f"{strategy}_net_return"] = net
        equity[f"{strategy}_equity"] = (1 + net).cumprod()
    equity.to_csv(run_dir / "equity_curves.csv", index_label="date")
    position_rows = []
    for strategy, position_frame in positions_by_strategy.items():
        long = position_frame.stack().rename("position").reset_index()
        long.columns = ["date", "ticker", "position"]
        long["strategy"] = strategy
        long["weight"] = long["position"] / len(tickers)
        position_rows.append(long)
    pd.concat(position_rows, ignore_index=True).to_csv(
        run_dir / "positions.csv", index=False
    )

    metrics_payload = {
        "strategies": strategy_metrics,
        "cost_sensitivity": cost_sensitivity,
        "calendar_year_returns": year_table.reset_index().to_dict(orient="records"),
        "fold_strategy_summary": fold_strategy_summary,
        "placebo": placebo_results,
        "stationary_bootstrap": bootstrap_results,
        "model_fold_metrics": fold_records,
        "data_summary": data_summaries,
        "cash_source": cash_source,
        "warnings": warnings,
    }
    json_dump(run_dir / "metrics.json", metrics_payload)
    timed_stage("Strategy evaluation and artifacts", started)

    metrics_table = pd.DataFrame(strategy_metrics).T
    year_text = year_table.to_string(float_format=lambda value: f"{value:.3f}")
    cost_lines = [
        f"{row['strategy']} @ {row['cost_bps']:g}bps: "
        f"CAGR {row['cagr']:.3f}, Sharpe {row['sharpe']:.3f}, "
        f"excess Sharpe {row['excess_sharpe']:.3f}"
        for row in cost_sensitivity
    ]
    fold_lines = [
        f"{name}: mean Sharpe {item['mean_sharpe']:.3f}, "
        f"std {item['std_sharpe']:.3f}, positive {item['share_positive']:.1%}"
        for name, item in fold_strategy_summary.items()
    ]
    paste_lines = [
        f"TRIAL #{trial_number}",
        "TREND POC - HISTORICAL RESEARCH ONLY",
        f"Timestamp: {timestamp}",
        f"Cash source: {cash_source}",
        "Config:",
        *textwrap.wrap(json.dumps(config_dict, sort_keys=True), width=96),
        "Data summary:",
    ]
    for summary in data_summaries:
        paste_lines.extend(textwrap.wrap(json.dumps(summary, sort_keys=True), width=96))
    paste_lines.extend(["Strategy metrics (net of configured costs):"])
    paste_lines.extend(
        line for table_line in metrics_table.to_string(
            float_format=lambda value: f"{value:.4f}"
        ).splitlines() for line in textwrap.wrap(
            table_line, width=96, break_long_words=True, break_on_hyphens=False
        )
    )
    paste_lines.extend(["Cost sensitivity (CAGR, Sharpe, excess Sharpe):", *cost_lines])
    paste_lines.append("Calendar-year net returns:")
    paste_lines.extend(
        line for table_line in year_text.splitlines() for line in textwrap.wrap(
            table_line, width=96, break_long_words=True, break_on_hyphens=False
        )
    )
    paste_lines.extend(["Per-fold Sharpe summary:", *fold_lines])
    paste_lines.append("Placebo percentiles (percentile of real net Sharpe):")
    paste_lines.extend(
        f"{name}: real {item['real_net_sharpe']:.3f}, percentile "
        f"{item['placebo_percentile']:.1f}"
        for name, item in placebo_results.items()
    )
    paste_lines.append("Stationary bootstrap Sharpe difference vs Baseline-A:")
    paste_lines.extend(
        f"{name}: 95% interval [{item['difference_ci_2_5']:.3f}, "
        f"{item['difference_ci_97_5']:.3f}], share > 0 "
        f"{item['share_above_zero']:.1%}"
        for name, item in bootstrap_results.items()
    )
    paste_lines.append("Warnings:")
    paste_lines.extend(compact_warning_lines(warnings) or ["None."])
    paste_lines.extend(["KNOWN LIMITATIONS:", *KNOWN_LIMITATIONS])
    paste_lines = [
        part
        for line in paste_lines
        for part in (textwrap.wrap(
            line, width=96, break_long_words=True, break_on_hyphens=False
        ) or [""])
    ]
    paste_path = run_dir / "paste_me.txt"
    paste_path.write_text("\n".join(paste_lines) + "\n", encoding="utf-8")
    if len(paste_lines) > 150:
        raise RuntimeError(f"paste_me.txt exceeds 150 lines ({len(paste_lines)}).")
    if any(len(line) >= 100 for line in paste_lines):
        raise RuntimeError("paste_me.txt contains a line at or above 100 characters.")

    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_row: dict[str, Any] = {
        "timestamp": timestamp,
        "git_hash": git_hash(),
        "config_json": json.dumps(_json_safe(config_dict), sort_keys=True),
        "metrics_json": json.dumps(_json_safe(strategy_metrics), sort_keys=True),
    }
    for strategy, result in strategy_metrics.items():
        key = strategy.lower().replace("-", "_").replace(" ", "_")
        experiment_row[f"{key}_cagr"] = result["cagr"]
        experiment_row[f"{key}_sharpe"] = result["sharpe"]
    with experiment_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(experiment_row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(_json_safe(experiment_row))
    LOGGER.info("Run complete. Paste-ready report: %s", paste_path.resolve())
    print(f"paste_me.txt: {paste_path.resolve()}")
    for handler in LOGGER.handlers[:]:
        handler.flush()
        handler.close()
        LOGGER.removeHandler(handler)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        LOGGER.exception("Research run failed: %s", error)
        raise
