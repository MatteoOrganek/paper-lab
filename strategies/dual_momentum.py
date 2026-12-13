import pandas as pd
from strategies.registry import StrategySpec


def target_weights(history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec) -> dict[str, float]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values(["ticker", "date"])
    lookback = int(spec.params["lookback"])
    hold_count = int(spec.params["hold_count"])
    ranked: list[tuple[str, float]] = []
    for ticker in spec.universe:
        values = frame[frame["ticker"].astype(str) == ticker]["close"].astype(float)
        if len(values) > lookback:
            ret = values.iloc[-1] / values.iloc[-1-lookback] - 1
            if ret > 0:
                ranked.append((ticker, ret))
    ranked.sort(key=lambda item: item[1], reverse=True)
    selected = ranked[:hold_count]
    return {ticker: 1.0 / hold_count for ticker, _ in selected}
