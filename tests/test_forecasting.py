import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    add_calendar_and_history_features,
    recursive_forecast,
    calculate_forecast_metrics,
    ENRICHED_MODEL_FEATURES,
)


class LagPersistenceModel:
    def __init__(self):
        self.seen_features = []

    def predict(self, frame):
        self.seen_features.append(frame.copy())
        return frame["lag_1"].to_numpy(dtype=float) + 1.0


def make_history(days=35):
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame({
        "date": dates,
        "city": "Ahmedabad",
        "orders": np.arange(10, 10 + days, dtype=float),
        "active_subscribers": np.arange(100, 100 + days, dtype=float),
        "promotion_running": 0,
        "public_holiday": 0,
    })


def test_feature_engineering_uses_previous_day_values():
    daily = make_history()
    featured = add_calendar_and_history_features(daily)

    assert np.isnan(featured.loc[0, "lag_1"])
    assert featured.loc[1, "lag_1"] == daily.loc[0, "orders"]
    assert featured.loc[1, "lag_active_subscribers"] == 100
    assert featured.loc[28, "rolling_mean_7"] == pytest.approx(
        daily.loc[21:27, "orders"].mean()
    )


def test_recursive_enriched_forecast_uses_known_covariates_and_lagged_subscribers():
    history = make_history()
    start = history["date"].max() + pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=2, freq="D")

    schedule = pd.DataFrame({
        "date": dates,
        "city": ["Ahmedabad", "Ahmedabad"],
        "active_subscribers": [140, 141],
        "promotion_running": [1, 0],
        "public_holiday": [0, 1],
    })

    model = LagPersistenceModel()
    result = recursive_forecast(
        model,
        history,
        dates[0],
        dates[-1],
        feature_columns=ENRICHED_MODEL_FEATURES,
        known_covariates_df=schedule,
    )

    assert len(result) == 2
    assert (result["predicted_orders"] >= 0).all()
    # The first forecast day sees the last historical subscriber count.
    assert model.seen_features[0].loc[0, "lag_active_subscribers"] == 134
    # The next forecast day sees the previous forecast day's known subscriber count.
    assert model.seen_features[1].loc[0, "lag_active_subscribers"] == 140
    assert model.seen_features[0].loc[0, "promotion_running"] == 1
    assert model.seen_features[1].loc[0, "public_holiday"] == 1


def test_recursive_forecast_rejects_insufficient_history():
    history = make_history(days=20)
    model = LagPersistenceModel()

    with pytest.raises(ValueError, match="Not enough complete recent order history"):
        recursive_forecast(
            model,
            history,
            "2026-01-21",
            "2026-01-22",
        )


def test_forecast_metrics_report_mae_and_wape():
    actual = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "city": ["Ahmedabad", "Ahmedabad"],
        "orders": [10, 20],
    })
    predicted = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "city": ["Ahmedabad", "Ahmedabad"],
        "predicted_orders": [12, 18],
    })

    metrics = calculate_forecast_metrics(actual, predicted)

    assert metrics["MAE"] == pytest.approx(2.0)
    assert metrics["WAPE (%)"] == pytest.approx(100 * 4 / 30)
    assert metrics["Evaluation Records"] == 2
