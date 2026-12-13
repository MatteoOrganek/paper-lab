import unittest
import tempfile
import json
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

import trend_poc
from ml_core import (
    FEATURE_COLUMNS, VOLUME_FEATURE, _is_scheduled_refit, build_features,
    build_model_features, fit_model, make_model, model_version,
    precompute_target_weights,
)
from strategies import ml_gbm, ml_logit
from strategies.registry import BY_ID, spec_hash


class MLParityTests(unittest.TestCase):
    def test_features_match_research_harness_on_fixed_series(self) -> None:
        dates = pd.bdate_range("2018-01-02", periods=520)
        index = np.arange(len(dates), dtype=float)
        close = 80 + index * 0.07 + np.sin(index / 11) * 2
        volume = 1_000_000 + 900 * index + np.cos(index / 7) * 20_000
        history = pd.DataFrame({
            "date": dates, "ticker": "SYN", "close": close,
            "adj_close": close, "volume": volume,
        })
        actual = build_features(history)
        research = trend_poc.make_features(pd.DataFrame(
            {"Close": close, "Volume": volume}, index=dates
        ))
        for column in (*FEATURE_COLUMNS, VOLUME_FEATURE):
            np.testing.assert_allclose(
                actual[column].to_numpy(dtype=float),
                research[column].to_numpy(dtype=float),
                rtol=1e-12, atol=1e-12, equal_nan=True,
                err_msg=f"feature differs: {column}",
            )

    def test_estimators_match_research_trial_three_parameters(self) -> None:
        research = trend_poc.make_models(seed=42)
        for kind, research_name in (("logit", "ML-logit"), ("gbm", "ML-gbm")):
            actual = make_model(kind)
            self.assertEqual(
                actual.named_steps["model"].get_params(),
                research[research_name].named_steps["model"].get_params(),
            )
            self.assertEqual(
                actual.named_steps["imputer"].get_params(),
                research[research_name].named_steps["imputer"].get_params(),
            )
        self.assertEqual(
            make_model("logit").named_steps["scaler"].get_params(),
            research["ML-logit"].named_steps["scaler"].get_params(),
        )

    def test_ml_spec_hash_includes_feature_and_model_version(self) -> None:
        for spec_id, kind in (("ml_logit", "logit"), ("ml_gbm", "gbm")):
            spec = BY_ID[spec_id]
            self.assertEqual(spec.params["model_version"], model_version(kind))
            changed = spec.__class__(
                **{
                    **spec.__dict__,
                    "params": {**spec.params, "model_version": "changed"},
                }
            )
            self.assertNotEqual(spec_hash(spec), spec_hash(changed))

    def test_ml_strategies_only_suppress_insufficient_history(self) -> None:
        dates = pd.bdate_range("2018-01-02", periods=30)
        history = pd.DataFrame({
            "date": dates, "ticker": "SPY", "close": np.arange(30, dtype=float) + 10,
        })
        for module, spec_id in ((ml_logit, "ml_logit"), (ml_gbm, "ml_gbm")):
            self.assertEqual(
                module.target_weights(history, dates[-1], BY_ID[spec_id], Path("tmp")),
                {},
            )
            with unittest.mock.patch.object(
                module, "fit_model", side_effect=ValueError("broken model")
            ):
                with self.assertRaisesRegex(ValueError, "broken model"):
                    module.target_weights(
                        history, dates[-1], BY_ID[spec_id], Path("tmp")
                    )

    def test_chronological_ml_precompute_matches_strategy_targets(self) -> None:
        schedule = __import__("pandas_market_calendars").get_calendar("NYSE").schedule(
            start_date="2008-01-01", end_date="2012-01-01"
        )
        dates = pd.DatetimeIndex(schedule.index)
        values = np.arange(len(dates), dtype=float)
        rows = []
        for offset, ticker in enumerate(BY_ID["ml_logit"].universe):
            close = 80 + offset + values * 0.02 + np.sin(values / (9 + offset)) * 2
            rows.extend(
                {"date": day, "ticker": ticker, "close": price}
                for day, price in zip(dates, close)
            )
        history = pd.DataFrame(rows)
        features = build_model_features(history)
        test_dates = [pd.Timestamp(day).tz_localize(None) for day in dates[350:700]]
        selected = {test_dates[0], test_dates[1], test_dates[40], test_dates[-1]}
        selected.update(day for day in test_dates if _is_scheduled_refit(day))

        with tempfile.TemporaryDirectory() as directory:
            for spec_id, kind, module in (
                ("ml_logit", "logit", ml_logit),
                ("ml_gbm", "gbm", ml_gbm),
            ):
                spec = BY_ID[spec_id]
                precomputed = precompute_target_weights(
                    features, test_dates, kind, spec_id,
                    Path(directory) / f"{spec_id}-precomputed",
                    spec.universe, float(spec.params["enter_margin"]),
                )
                reference_dir = Path(directory) / f"{spec_id}-reference"
                for as_of in sorted(selected):
                    expected = precomputed[as_of]
                    actual = module.target_weights(
                        history[history["date"] <= as_of], as_of, spec,
                        reference_dir, precomputed_features=features,
                    )
                    self.assertEqual(expected, actual, f"{spec_id} {as_of.date()}")

    def test_scheduled_refit_boundary_is_only_first_january_or_july_session(self) -> None:
        self.assertTrue(_is_scheduled_refit(pd.Timestamp("2024-12-31")))
        self.assertTrue(_is_scheduled_refit(pd.Timestamp("2024-06-28")))
        self.assertFalse(_is_scheduled_refit(pd.Timestamp("2025-01-02")))

    def test_scheduled_model_refit_is_logged_once(self) -> None:
        schedule = __import__("pandas_market_calendars").get_calendar("NYSE").schedule(
            start_date="2023-01-01", end_date="2024-12-31"
        )
        dates = pd.DatetimeIndex(schedule.index)
        values = np.arange(len(dates), dtype=float)
        history = pd.DataFrame({
            "date": dates, "ticker": "SYN",
            "close": 100 + values * 0.02 + np.sin(values / 9),
        })
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            as_of = pd.Timestamp("2024-12-31")
            fit_model(history, as_of, "logit", "ml_logit", data_dir)
            fit_model(history, as_of, "logit", "ml_logit", data_dir)
            records = [
                json.loads(line) for line in (data_dir / "ml_refits.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()
