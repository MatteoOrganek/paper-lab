"""Shared frozen feature and model helpers for local paper strategies."""

from __future__ import annotations

import json
import hashlib
import inspect
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger("ml_core")
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
MIN_TRAINING_SAMPLES = 100

if "alpha" not in inspect.signature(LogisticRegression).parameters:
    raise RuntimeError(
        "The installed scikit-learn LogisticRegression must support the alpha parameter."
    )


class InsufficientTrainingHistory(ValueError):
    """Raised when fewer than the documented minimum labelled samples are available."""


FEATURE_COLUMNS = (
    "log_return_1", "log_return_5", "log_return_21", "log_return_63",
    "log_return_126", "log_return_252", "realized_vol_21",
    "realized_vol_63", "distance_sma_50", "distance_sma_200", "rsi_14",
)
VOLUME_FEATURE = "volume_z_21_252"


def build_features(history: pd.DataFrame) -> pd.DataFrame:
    frame = history.sort_values(["ticker", "date"]).copy()
    if "adj_close" in frame.columns:
        frame["close"] = frame["adj_close"]
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"])
    pieces: list[pd.DataFrame] = []
    for _, prices in frame.groupby("ticker", sort=False):
        prices = prices.sort_values("date").copy()
        close = prices["close"].astype(float)
        log_close = np.log(close.where(close > 0))
        for period in (1, 5, 21, 63, 126, 252):
            prices[f"log_return_{period}"] = log_close - log_close.shift(period)
        daily_returns = log_close.diff()
        prices["realized_vol_21"] = daily_returns.rolling(21, min_periods=21).std()
        prices["realized_vol_63"] = daily_returns.rolling(63, min_periods=63).std()
        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        prices["distance_sma_50"] = 100 * (close / sma50 - 1)
        prices["distance_sma_200"] = 100 * (close / sma200 - 1)
        changes = close.diff()
        gains = changes.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        losses = (-changes.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        relative_strength = gains / losses.replace(0, np.nan)
        prices["rsi_14"] = 100 - 100 / (1 + relative_strength)
        prices.loc[(losses == 0) & (gains > 0), "rsi_14"] = 100.0
        prices.loc[(losses == 0) & (gains == 0), "rsi_14"] = 50.0
        volume_col = "Volume" if "Volume" in prices else "volume" if "volume" in prices else None
        if volume_col and prices[volume_col].notna().any():
            volume_mean = prices[volume_col].astype(float).rolling(21, min_periods=21).mean()
            reference_mean = volume_mean.rolling(252, min_periods=252).mean()
            reference_std = volume_mean.rolling(252, min_periods=252).std()
            prices[VOLUME_FEATURE] = (volume_mean - reference_mean) / reference_std.replace(0, np.nan)
        prices["return_252"] = close / close.shift(252) - 1
        prices["above_sma_200"] = (close > sma200).astype(float).where(sma200.notna())
        pieces.append(prices)
    frame = pd.concat(pieces, ignore_index=True).sort_values(["date", "ticker"])
    return frame


def make_model(kind: str) -> Pipeline:
    if kind == "logit":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(alpha=10, max_iter=1000)),
        ])
    if kind == "gbm":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200,
                l2_regularization=1.0, random_state=42,
            )),
        ])
    raise ValueError(f"Unknown model kind: {kind}")


def model_version(kind: str) -> str:
    if kind not in ("logit", "gbm"):
        raise ValueError(f"Unknown model kind: {kind}")
    model_parameters = {
        "imputer": {"strategy": "median"},
        "logit": {
            "scaler": {"with_mean": True, "with_std": True},
            "estimator": {"alpha": 10, "max_iter": 1000},
        },
        "gbm": {
            "estimator": {
                "max_depth": 3, "learning_rate": 0.05, "max_iter": 200,
                "l2_regularization": 1.0, "random_state": 42,
            },
        },
    }[kind]
    payload = {
        "feature_columns": FEATURE_COLUMNS,
        "volume_feature": VOLUME_FEATURE,
        "feature_code": inspect.getsource(build_features),
        "estimator_code": inspect.getsource(make_model),
        "parameters": model_parameters,
        "scikit_learn": sklearn.__version__,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _next_session(day: pd.Timestamp) -> pd.Timestamp:
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=(day + pd.Timedelta(days=1)).date(),
        end_date=(day + pd.Timedelta(days=14)).date(),
    )
    if schedule.empty:
        raise ValueError(f"No NYSE session found after {day.date()}.")
    return pd.Timestamp(schedule.index[0]).tz_localize(None)


def _is_scheduled_refit(as_of: pd.Timestamp) -> bool:
    as_of = pd.Timestamp(as_of)
    if as_of.month not in (6, 12):
        return False
    next_day = _next_session(as_of)
    if next_day.month not in (1, 7):
        return False
    month_start = pd.Timestamp(next_day.year, next_day.month, 1)
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=month_start.date(),
        end_date=(month_start + pd.Timedelta(days=14)).date(),
    )
    first_session = pd.Timestamp(schedule.index[0]).tz_localize(None)
    return next_day == first_session


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = list(FEATURE_COLUMNS)
    if VOLUME_FEATURE in frame:
        columns.append(VOLUME_FEATURE)
    return columns


def _add_labels(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    future = frame.groupby("ticker", sort=False)["close"].shift(-5)
    frame["label"] = ((future / frame["close"] - 1) > 0).astype(float)
    frame.loc[future.isna(), "label"] = np.nan
    frame["label_end"] = frame.groupby("ticker", sort=False)["date"].shift(-5)
    return frame


def build_model_features(history: pd.DataFrame) -> pd.DataFrame:
    """Build causal features and labels once for chronological model evaluation."""
    return _add_labels(build_features(history))


def fit_model(
    features: pd.DataFrame,
    as_of: pd.Timestamp,
    kind: str,
    strategy_id: str | None = None,
    data_dir: Path | None = None,
) -> tuple[object, float, pd.DataFrame]:
    as_of = pd.Timestamp(as_of)
    frame = build_features(features[pd.to_datetime(features["date"]) <= as_of].copy())
    return fit_model_precomputed(_add_labels(frame), as_of, kind, strategy_id, data_dir)


def fit_model_precomputed(
    features: pd.DataFrame,
    as_of: pd.Timestamp,
    kind: str,
    strategy_id: str | None = None,
    data_dir: Path | None = None,
) -> tuple[object, float, pd.DataFrame]:
    as_of = pd.Timestamp(as_of)
    frame = features[pd.to_datetime(features["date"]) <= as_of].copy()
    if "label" not in frame or "label_end" not in frame:
        frame = _add_labels(frame)
    feature_columns = _feature_columns(frame)
    train = frame[
        frame["label"].notna()
        & (frame["date"] < as_of)
        & (frame["label_end"] < as_of)
    ].dropna(subset=feature_columns)
    train = train.replace([np.inf, -np.inf], np.nan)
    if len(train) < MIN_TRAINING_SAMPLES:
        raise InsufficientTrainingHistory(
            f"Need at least {MIN_TRAINING_SAMPLES} labelled training rows; found {len(train)}."
        )
    if train["label"].nunique() < 2:
        raise ValueError("ML training labels contain only one class.")
    base_rate = float(train["label"].mean())
    cache = (data_dir or DATA_DIR / "strategies" / (strategy_id or kind)) / f"{kind}_model.pkl"
    current_model_version = model_version(kind)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cached_payload = None
    if cache.is_file():
        with cache.open("rb") as file:
            cached_payload = pickle.load(file)
    should_refit = (
        cached_payload is None
        or cached_payload.get("model_version") != current_model_version
        or (
            _is_scheduled_refit(as_of)
            and pd.Timestamp(cached_payload["refit_as_of"]) != as_of
        )
    )
    if should_refit:
        model = make_model(kind)
        model.fit(train[feature_columns], train["label"].astype(int))
        payload = {
            "model": model, "base_rate": base_rate, "refit_as_of": as_of,
            "model_version": current_model_version,
        }
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        with temporary.open("wb") as file:
            pickle.dump(payload, file)
        temporary.replace(cache)
        if strategy_id:
            log_refit(strategy_id, as_of, cache.parent, kind)
        refit_as_of = as_of
    else:
        payload = cached_payload
        model = payload["model"]
        base_rate = float(payload["base_rate"])
        refit_as_of = pd.Timestamp(payload["refit_as_of"])
    inferences = frame[
        (frame["date"] >= refit_as_of) & (frame["date"] <= as_of)
    ].dropna(subset=feature_columns).copy()
    probabilities = model.predict_proba(inferences[feature_columns])[:, 1]
    return model, base_rate, inferences.assign(probability=probabilities)


def precompute_target_weights(
    features: pd.DataFrame,
    as_of_dates: list[pd.Timestamp],
    kind: str,
    strategy_id: str,
    data_dir: Path,
    universe: tuple[str, ...],
    enter_margin: float,
) -> dict[pd.Timestamp, dict[str, float]]:
    """Evaluate daily ML positions once per session, fitting only on refit dates."""
    frame = features.sort_values(["date", "ticker"]).copy()
    if "label" not in frame or "label_end" not in frame:
        frame = _add_labels(frame)
    columns = _feature_columns(frame)
    daily_features = {
        pd.Timestamp(day): rows
        for day, rows in frame.groupby("date", sort=False)
    }
    active = {ticker: False for ticker in universe}
    current_model = None
    base_rate = 0.0
    results: dict[pd.Timestamp, dict[str, float]] = {}
    warned_short_history = False

    def apply_probabilities(rows: pd.DataFrame) -> None:
        for row in rows.sort_values(["date", "ticker"]).itertuples():
            ticker = str(row.ticker)
            probability = float(row.probability)
            if not active[ticker] and probability >= base_rate + enter_margin:
                active[ticker] = True
            elif active[ticker] and probability < base_rate:
                active[ticker] = False

    for as_of in sorted({pd.Timestamp(day) for day in as_of_dates}):
        should_reconstruct = (
            current_model is None or _is_scheduled_refit(as_of)
        )
        if should_reconstruct:
            try:
                current_model, base_rate, inferred = fit_model_precomputed(
                    frame, as_of, kind, strategy_id, data_dir
                )
            except InsufficientTrainingHistory as exc:
                if not warned_short_history:
                    LOGGER.warning("%s: %s", strategy_id, exc)
                    warned_short_history = True
                current_model = None
                active = {ticker: False for ticker in universe}
                results[as_of] = {}
                continue
            active = {ticker: False for ticker in universe}
            apply_probabilities(inferred)
        else:
            today = daily_features.get(as_of)
            if today is not None:
                today = today.dropna(subset=columns).copy()
            if today is not None and not today.empty:
                today["probability"] = current_model.predict_proba(
                    today[columns]
                )[:, 1]
                apply_probabilities(today)
        results[as_of] = {
            ticker: 1.0 / len(universe)
            for ticker, held in active.items() if held
        }
    return results


def log_refit(spec_id: str, as_of: pd.Timestamp, data_dir: Path, kind: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "ml_refits.jsonl"
    record = {"strategy": spec_id, "as_of": as_of.strftime("%Y-%m-%d"),
              "kind": kind, "purged_days": 5, "window": "expanding"}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")
