import pandas as pd
from strategies.registry import StrategySpec


def target_weights(history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec) -> dict[str, float]:
    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)]
    available = set(frame.loc[frame["date"] == pd.Timestamp(as_of), "ticker"].astype(str))
    universe = [ticker for ticker in spec.universe if ticker in available]
    if not universe:
        universe = list(spec.universe)
    weight = 1.0 / len(universe)
    return {ticker: weight for ticker in universe}
