import numpy as np
import pandas as pd
from strategies.registry import StrategySpec


def target_weight_history(
    history: pd.DataFrame, spec: StrategySpec
) -> dict[pd.Timestamp, dict[str, float]]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.empty:
        return {}
    frame = frame.sort_values(["ticker", "date"])
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    active_by_ticker: dict[str, np.ndarray] = {}
    for ticker in spec.universe:
        values = frame[frame["ticker"].astype(str) == ticker].set_index("date")["close"].astype(float)
        if values.empty:
            continue
        changes = values.diff()
        gains = changes.clip(lower=0).rolling(2).mean()
        losses = (-changes.clip(upper=0)).rolling(2).mean()
        rsi = 100 - 100 / (1 + gains / losses.replace(0, float("nan")))
        sma200 = values.rolling(int(spec.params["sma_entry"])).mean()
        sma5 = values.rolling(int(spec.params["sma_exit"])).mean()
        observed = values.reindex(dates)
        closes = observed.ffill()
        def carried(indicator: pd.Series) -> pd.Series:
            aligned = indicator.reindex(dates)
            return aligned.ffill().where(observed.isna(), aligned)

        indicators = pd.DataFrame({
            "close": closes,
            "rsi": carried(rsi),
            "sma200": carried(sma200),
            "sma5": carried(sma5),
            "observed_count": observed.notna().astype(np.int64).cumsum(),
        })
        held_days = 0
        active = np.zeros(len(indicators), dtype=bool)
        closes = indicators["close"].to_numpy(dtype=float)
        rsis = indicators["rsi"].to_numpy(dtype=float)
        sma200_values = indicators["sma200"].to_numpy(dtype=float)
        sma5_values = indicators["sma5"].to_numpy(dtype=float)
        observed_counts = indicators["observed_count"].to_numpy(dtype=np.int64)
        for index, close in enumerate(closes):
            if (
                observed_counts[index] < int(spec.params["sma_entry"])
                or np.isnan(close)
            ):
                continue
            if held_days > 0:
                held_days += 1
                if close > sma5_values[index] or held_days > int(spec.params["max_hold"]):
                    held_days = 0
            elif (
                not np.isnan(rsis[index])
                and rsis[index] < int(spec.params["rsi_entry"])
                and close > sma200_values[index]
            ):
                held_days = 1
            active[index] = held_days > 0
        active_by_ticker[ticker] = active
    result: dict[pd.Timestamp, dict[str, float]] = {}
    for index, day in enumerate(dates):
        result[pd.Timestamp(day)] = {
            ticker: 1.0 / len(spec.universe)
            for ticker, active in active_by_ticker.items() if active[index]
        }
    return result


def target_weights(
    history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec
) -> dict[str, float]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)]
    path = target_weight_history(frame, spec)
    if not path:
        return {}
    return path[max(path)]
