import pandas as pd
from strategies.registry import StrategySpec


def target_weights(history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec) -> dict[str, float]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values(["ticker", "date"])
    lookback = int(spec.params["lookback"])
    result: dict[str, float] = {}
    for ticker in spec.universe:
        values = frame[frame["ticker"].astype(str) == ticker]["close"].astype(float)
        if len(values) >= lookback:
            if values.iloc[-1] > values.iloc[-lookback:].mean():
                result[ticker] = 1.0 / len(spec.universe)
    return result
