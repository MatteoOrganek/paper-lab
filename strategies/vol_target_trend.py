import math
import pandas as pd
from strategies.registry import StrategySpec


def target_weights(history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec) -> dict[str, float]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values(["ticker", "date"])
    trend = int(spec.params["trend_lookback"])
    vollook = int(spec.params["vol_lookback"])
    target = float(spec.params["annual_vol_target"])
    result: dict[str, float] = {}
    for ticker in spec.universe:
        values = frame[frame["ticker"].astype(str) == ticker]["close"].astype(float)
        if len(values) > max(trend, vollook):
            returns = values.pct_change().dropna().iloc[-vollook:]
            gate = values.iloc[-1] / values.iloc[-1-trend] - 1 > 0
            realised_vol = float(returns.std(ddof=1) * math.sqrt(252))
            if gate and realised_vol > 0:
                weight = (1.0 / len(spec.universe)) * min(1.0, target / realised_vol)
                result[ticker] = weight
    return result
