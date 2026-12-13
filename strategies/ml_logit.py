import logging
import pandas as pd
import os
from pathlib import Path
from ml_core import InsufficientTrainingHistory, fit_model, fit_model_precomputed
from strategies.registry import StrategySpec


LOGGER = logging.getLogger(__name__)


def target_weights(
    history: pd.DataFrame, as_of: pd.Timestamp, spec: StrategySpec,
    data_dir: Path | None = None,
    precomputed_features: pd.DataFrame | None = None,
) -> dict[str, float]:
    try:
        if precomputed_features is None:
            frame = history.copy()
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame[
                (frame["date"] <= as_of)
                & frame["ticker"].astype(str).isin(spec.universe)
            ]
            fit_result = fit_model(
                frame, pd.Timestamp(as_of), "logit", spec.id,
                data_dir or Path(os.environ.get("DATA_DIR", "./data"))
                / "strategies" / spec.id,
            )
        else:
            fit_result = fit_model_precomputed(
                precomputed_features, pd.Timestamp(as_of), "logit", spec.id,
                data_dir or Path(os.environ.get("DATA_DIR", "./data"))
                / "strategies" / spec.id,
            )
        _, median, inferred = fit_result
    except InsufficientTrainingHistory as exc:
        LOGGER.warning("%s: %s", spec.id, exc)
        return {}
    active = {ticker: False for ticker in spec.universe}
    for _, row in inferred.sort_values(["date", "ticker"]).iterrows():
        ticker = str(row["ticker"])
        probability = float(row["probability"])
        if not active[ticker] and probability >= median + float(spec.params["enter_margin"]):
            active[ticker] = True
        elif active[ticker] and probability < median:
            active[ticker] = False
    return {ticker: 1.0 / len(spec.universe) for ticker, held in active.items() if held}
