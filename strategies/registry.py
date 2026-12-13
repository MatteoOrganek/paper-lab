from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from ml_core import model_version


@dataclass(frozen=True)
class StrategySpec:
    id: str
    code: str
    name: str
    family: str
    rule_text: str
    params: dict
    universe: tuple[str, ...]
    rebalance: str
    warmup_days: int
    enabled: bool
    benchmark_id: str
    started_on: str


def spec_hash(spec: StrategySpec) -> str:
    payload = {
        "id": spec.id, "code": spec.code, "name": spec.name, "family": spec.family,
        "rule_text": spec.rule_text, "params": spec.params, "universe": spec.universe,
        "rebalance": spec.rebalance, "warmup_days": spec.warmup_days,
        "enabled": spec.enabled, "benchmark_id": spec.benchmark_id,
        "started_on": spec.started_on,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


UNIVERSE = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD")
SPECS: tuple[StrategySpec, ...] = (
    StrategySpec("bh_ew", "BH", "Equal-weight buy and hold", "benchmark",
                 "Hold all seven ETFs at equal weight; rebalance quarterly.",
                 {"weight_per_asset": 1 / 7}, UNIVERSE, "quarterly", 0,
                 True, "bh_ew", "2026-12-12"),
    StrategySpec("trend_252", "T2", "252-day trend", "trend",
                 "For each ETF, go long at 1/7 when its 252-session return is positive; otherwise cash.",
                 {"lookback": 252}, UNIVERSE, "daily", 252, True, "bh_ew", "2026-12-12"),
    StrategySpec("trend_sma200", "TS", "200-day SMA trend", "trend",
                 "For each ETF, go long at 1/7 when close is above its 200-day SMA; otherwise cash.",
                 {"lookback": 200}, UNIVERSE, "daily", 200, True, "bh_ew", "2026-12-12"),
    StrategySpec("dual_momentum", "DM", "Dual momentum", "relative_momentum",
                 "Monthly, rank 126-day returns and hold the positive top three at 1/3 each.",
                 {"lookback": 126, "hold_count": 3}, UNIVERSE, "monthly", 126,
                 True, "bh_ew", "2026-12-12"),
    StrategySpec("vol_target_trend", "VT", "Volatility-target trend", "risk",
                 "Apply the 252-day trend gate; size by 1/7 times the 10% annual-vol target divided by 63-day realised volatility.",
                 {"trend_lookback": 252, "vol_lookback": 63, "annual_vol_target": 0.10},
                 UNIVERSE, "daily", 252, True, "bh_ew", "2026-12-12"),
    StrategySpec("rsi2_reversion", "RV", "RSI(2) reversion", "reversion",
                 "Enter RSI(2)<10 names above SMA200 at 1/4; RSI(2) uses simple rolling means. Exit above SMA5 or after 10 sessions.",
                 {"universe": ("SPY", "QQQ", "IWM", "EFA"), "rsi_lookback": 2,
                  "rsi_entry": 10, "sma_entry": 200, "sma_exit": 5, "max_hold": 10},
                 ("SPY", "QQQ", "IWM", "EFA"), "daily", 200, True, "bh_ew", "2026-12-12"),
    StrategySpec("ml_logit", "ML", "Frozen logit trial 3", "machine_learning",
                 "Use the frozen trial-3 relative-threshold logistic model, refitted every six months with purge. Hysteresis state resets at refits, unlike the research harness.",
                 {"trial": 3, "threshold_mode": "relative", "enter_margin": 0.02,
                  "refit_months": 6, "purge_days": 5,
                  "model_version": model_version("logit")}, UNIVERSE, "daily", 252,
                 True, "bh_ew", "2026-12-12"),
    StrategySpec("ml_gbm", "MG", "Frozen GBM trial 3", "machine_learning",
                 "Use the frozen trial-3 relative-threshold gradient-boosting model, refitted every six months with purge. Hysteresis state resets at refits, unlike the research harness.",
                 {"trial": 3, "threshold_mode": "relative", "enter_margin": 0.02,
                  "refit_months": 6, "purge_days": 5,
                  "model_version": model_version("gbm")}, UNIVERSE, "daily", 252,
                 True, "bh_ew", "2026-12-12"),
    StrategySpec("earnings_event", "EE", "Earnings event", "event",
                 "Wrap the historical earnings-event research simulator; disabled until an events file exists.",
                 {}, ("SPY",), "daily", 0, False, "bh_ew", "2026-12-12"),
)

BY_ID = {spec.id: spec for spec in SPECS}
