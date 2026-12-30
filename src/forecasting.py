from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

BASE_MODEL_FEATURES = [
    "city",
    "day_of_week",
    "day",
    "month",
    "is_weekend",
    "week_of_year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]

ENRICHED_MODEL_FEATURES = BASE_MODEL_FEATURES + [
    "lag_active_subscribers",
    "promotion_running",
    "public_holiday",
]

# Backward-compatible name for code that imports MODEL_FEATURES.
MODEL_FEATURES = BASE_MODEL_FEATURES


def add_calendar_and_history_features(daily_df):
    """
    Add calendar, order-history, and business-context features.

    Business-context features:
    - lag_active_subscribers: previous available day's subscriber count
    - promotion_running: current-day promotion indicator (must be known
      before the forecast is issued)
    - public_holiday: current-day holiday indicator (must be known
      before the forecast is issued)

    Current-day orders are never used to create predictor features.
    """
    required = {"date", "city", "orders"}
    missing = required.difference(daily_df.columns)
    if missing:
        raise ValueError(f"Daily order data is missing columns: {sorted(missing)}")

    frame = daily_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Invalid dates found in daily order data.")

    frame = frame.sort_values(["city", "date"]).copy()

    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["day"] = frame["date"].dt.day
    frame["month"] = frame["date"].dt.month
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    frame["week_of_year"] = frame["date"].dt.isocalendar().week.astype(int)

    for lag in [1, 7, 14, 28]:
        frame[f"lag_{lag}"] = frame.groupby("city")["orders"].shift(lag)

    frame["rolling_mean_7"] = (
        frame.groupby("city")["orders"]
        .transform(lambda values: values.shift(1).rolling(7, min_periods=7).mean())
    )
    frame["rolling_mean_28"] = (
        frame.groupby("city")["orders"]
        .transform(lambda values: values.shift(1).rolling(28, min_periods=28).mean())
    )

    if "active_subscribers" in frame.columns:
        frame["lag_active_subscribers"] = (
            frame.groupby("city")["active_subscribers"].shift(1)
        )
    else:
        frame["lag_active_subscribers"] = np.nan

    for column in ["promotion_running", "public_holiday"]:
        if column not in frame.columns:
            frame[column] = 0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0/1 values.")

    return frame


def prepare_forecasting_data():
    """Load cleaned daily orders and build baseline/enriched modelling frames."""
    print("=" * 60)
    print("PHASE 4: FORECAST DATA PREPARATION")
    print("=" * 60)

    daily_df = pd.read_csv(
        PROCESSED_DATA_DIR / "daily_city_orders_cleaned.csv"
    )
    forecast_data_df = add_calendar_and_history_features(daily_df)

    base_model_df = forecast_data_df.dropna(
        subset=["orders"] + BASE_MODEL_FEATURES
    ).copy()

    enriched_model_df = forecast_data_df.dropna(
        subset=["orders"] + ENRICHED_MODEL_FEATURES
    ).copy()

    print("Historical dataset:", forecast_data_df.shape)
    print("Cities:", forecast_data_df["city"].nunique())
    print("Baseline modelling rows:", len(base_model_df))
    print("Enriched modelling rows:", len(enriched_model_df))
    print(
        "Enriched features:",
        ["lag_active_subscribers", "promotion_running", "public_holiday"]
    )

    return forecast_data_df, base_model_df, enriched_model_df


def create_forecast_model(feature_columns=BASE_MODEL_FEATURES):
    """Create a Random Forest pipeline for a supplied feature set."""
    feature_columns = list(feature_columns)
    numeric_features = [
        column for column in feature_columns if column != "city"
    ]

    transformers = []
    if "city" in feature_columns:
        transformers.append(
            ("city_encoder", OneHotEncoder(handle_unknown="ignore"), ["city"])
        )
    transformers.append(("numeric", "passthrough", numeric_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _known_covariate_lookup(covariates_df):
    """Create a lookup for date/city covariates that are known in advance."""
    if covariates_df is None or covariates_df.empty:
        return {}

    frame = covariates_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    lookup = {}
    for row in frame.to_dict("records"):
        if pd.isna(row.get("date")):
            continue
        lookup[(pd.Timestamp(row["date"]), row["city"])] = row
    return lookup


def recursive_forecast(
    model,
    history_df,
    start_date,
    end_date,
    feature_columns=BASE_MODEL_FEATURES,
    known_covariates_df=None,
):
    """
    Generate recursive forecasts for all cities.

    For enriched forecasts:
    - lag_active_subscribers uses the latest subscriber count available
      before the prediction date; it is carried forward when unknown.
    - promotion_running and public_holiday use supplied date/city
      schedules. Missing future schedule entries default to 0 and are
      explicitly recorded as assumptions in model metadata.
    """
    history_df = history_df.copy()
    history_df["date"] = pd.to_datetime(history_df["date"], errors="coerce")
    history_df = history_df.dropna(subset=["date"]).sort_values(["city", "date"])

    cities = sorted(history_df["city"].dropna().unique())
    if not cities:
        raise ValueError("No cities available for recursive forecasting.")

    enriched = "lag_active_subscribers" in feature_columns
    city_order_history = {}
    city_subscriber_latest = {}

    for city in cities:
        city_data = history_df[history_df["city"] == city].sort_values("date")
        orders = city_data["orders"].tolist()
        if len(orders) < 28 or not np.isfinite(np.asarray(orders[-28:], dtype=float)).all():
            raise ValueError(f"Not enough complete recent order history for city: {city}")
        city_order_history[city] = [float(value) for value in orders]

        if enriched:
            if "active_subscribers" not in city_data.columns:
                raise ValueError(
                    "Enriched forecasting requires active_subscribers in history."
                )
            available_subscribers = pd.to_numeric(
                city_data["active_subscribers"], errors="coerce"
            ).dropna()
            if available_subscribers.empty:
                raise ValueError(
                    f"No historical subscriber count available for {city}."
                )
            city_subscriber_latest[city] = float(available_subscribers.iloc[-1])

    covariate_lookup = _known_covariate_lookup(known_covariates_df)
    forecast_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    forecasts = []

    for current_date in forecast_dates:
        daily_rows = []

        for city in cities:
            order_history = city_order_history[city]
            row = {
                "city": city,
                "day_of_week": current_date.dayofweek,
                "day": current_date.day,
                "month": current_date.month,
                "is_weekend": int(current_date.dayofweek in [5, 6]),
                "week_of_year": int(current_date.isocalendar().week),
                "lag_1": order_history[-1],
                "lag_7": order_history[-7],
                "lag_14": order_history[-14],
                "lag_28": order_history[-28],
                "rolling_mean_7": float(np.mean(order_history[-7:])),
                "rolling_mean_28": float(np.mean(order_history[-28:])),
            }

            covariate_row = covariate_lookup.get((pd.Timestamp(current_date), city), {})

            if enriched:
                row["lag_active_subscribers"] = city_subscriber_latest[city]
                row["promotion_running"] = int(
                    covariate_row.get("promotion_running", 0)
                    if pd.notna(covariate_row.get("promotion_running", 0))
                    else 0
                )
                row["public_holiday"] = int(
                    covariate_row.get("public_holiday", 0)
                    if pd.notna(covariate_row.get("public_holiday", 0))
                    else 0
                )

            daily_rows.append(row)

        features_df = pd.DataFrame(daily_rows)
        predictions = np.maximum(
            np.asarray(model.predict(features_df[feature_columns]), dtype=float),
            0,
        )

        for city, prediction in zip(cities, predictions):
            forecasts.append({
                "date": current_date,
                "city": city,
                "predicted_orders": float(prediction),
            })
            city_order_history[city].append(float(prediction))

            # For a backtest, current-day subscribers are observed in the
            # supplied historical data and become the next day's lag.
            # For future dates without known subscriber data, carry forward
            # the last available subscriber count.
            covariate_row = covariate_lookup.get((pd.Timestamp(current_date), city), {})
            subscriber_value = covariate_row.get("active_subscribers")
            if enriched and subscriber_value is not None and pd.notna(subscriber_value):
                city_subscriber_latest[city] = float(subscriber_value)

    result = pd.DataFrame(forecasts)
    if result.empty:
        raise ValueError("Forecast date range produced no predictions.")
    if result["predicted_orders"].isna().any() or (result["predicted_orders"] < 0).any():
        raise ValueError("Forecast predictions must be non-missing and non-negative.")
    return result


def calculate_forecast_metrics(actual_df, prediction_df):
    """Calculate MAE and WAPE on matching non-missing actual/predicted records."""
    evaluation_df = actual_df[
        ["date", "city", "orders"]
    ].merge(
        prediction_df,
        on=["date", "city"],
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["orders", "predicted_orders"])

    if evaluation_df.empty:
        raise ValueError("No matching records available for forecast evaluation.")

    mae = mean_absolute_error(
        evaluation_df["orders"],
        evaluation_df["predicted_orders"],
    )
    total_actual = evaluation_df["orders"].sum()
    if total_actual == 0:
        raise ValueError("WAPE is undefined when total actual orders are zero.")

    wape = (
        np.abs(
            evaluation_df["orders"] - evaluation_df["predicted_orders"]
        ).sum() / total_actual
    ) * 100

    return {
        "MAE": float(mae),
        "WAPE (%)": float(wape),
        "Evaluation Records": int(len(evaluation_df)),
    }


def _seasonal_naive_forecast(history_df, start_date, end_date):
    """Recursive seasonal-naive forecast using the previous week's value."""
    history_df = history_df.copy()
    history_df["date"] = pd.to_datetime(history_df["date"])
    cities = sorted(history_df["city"].unique())
    histories = {}

    for city in cities:
        city_data = history_df[history_df["city"] == city].sort_values("date")
        values = city_data["orders"].dropna().astype(float).tolist()
        if len(values) < 7:
            raise ValueError(f"Not enough history for seasonal naive: {city}")
        histories[city] = values

    rows = []
    for current_date in pd.date_range(start_date, end_date, freq="D"):
        for city in cities:
            prediction = max(float(histories[city][-7]), 0.0)
            rows.append({
                "date": current_date,
                "city": city,
                "predicted_orders": prediction,
            })
            histories[city].append(prediction)
    return pd.DataFrame(rows)


def run_forecasting():
    """
    Compare the original baseline with a business-feature model and
    seasonal-naive benchmark. Select the better ML model by validation
    WAPE, retrain it on all eligible historical data, and forecast June 2026.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    forecast_data_df, base_model_df, enriched_model_df = prepare_forecasting_data()

    validation_start = pd.Timestamp("2026-05-04")
    validation_end = pd.Timestamp("2026-05-31")

    train_history_df = forecast_data_df[
        forecast_data_df["date"] < validation_start
    ].copy()
    validation_actual_df = forecast_data_df[
        (forecast_data_df["date"] >= validation_start)
        & (forecast_data_df["date"] <= validation_end)
    ].copy()

    validation_rows = []
    validation_predictions = {}
    candidate_specs = [
        ("Random Forest Baseline", BASE_MODEL_FEATURES, base_model_df, False),
        ("Random Forest + Business Features", ENRICHED_MODEL_FEATURES, enriched_model_df, True),
    ]

    for model_name, feature_columns, eligible_df, enriched in candidate_specs:
        train_df = eligible_df[eligible_df["date"] < validation_start].copy()
        if train_df.empty:
            raise ValueError(f"No training data available for {model_name}.")

        model = create_forecast_model(feature_columns)
        model.fit(train_df[feature_columns], train_df["orders"])

        prediction_df = recursive_forecast(
            model=model,
            history_df=train_history_df,
            start_date=validation_start,
            end_date=validation_end,
            feature_columns=feature_columns,
            known_covariates_df=forecast_data_df if enriched else None,
        )

        metrics = calculate_forecast_metrics(
            validation_actual_df, prediction_df
        )
        validation_rows.append({"Model": model_name, **metrics})
        validation_predictions[model_name] = prediction_df

        print(f"\n{model_name} validation metrics:")
        print(metrics)

    baseline_prediction_df = _seasonal_naive_forecast(
        train_history_df, validation_start, validation_end
    )
    baseline_metrics = calculate_forecast_metrics(
        validation_actual_df, baseline_prediction_df
    )
    validation_rows.append({
        "Model": "Seasonal Naive",
        **baseline_metrics,
    })

    validation_metrics_df = pd.DataFrame(validation_rows).sort_values(
        "WAPE (%)", ascending=True
    )
    validation_metrics_df.to_csv(
        OUTPUT_DIR / "forecast_validation_metrics.csv",
        index=False,
    )

    # Select the better ML candidate only; seasonal naive remains a benchmark.
    ml_results = validation_metrics_df[
        validation_metrics_df["Model"].isin(
            ["Random Forest Baseline", "Random Forest + Business Features"]
        )
    ].sort_values("WAPE (%)")

    selected_model_name = ml_results.iloc[0]["Model"]
    selected_features = (
        ENRICHED_MODEL_FEATURES
        if selected_model_name == "Random Forest + Business Features"
        else BASE_MODEL_FEATURES
    )
    selected_prediction_df = validation_predictions[selected_model_name]

    selected_prediction_df.to_csv(
        OUTPUT_DIR / "forecast_validation_predictions.csv",
        index=False,
    )

    print("\nFORECAST MODEL COMPARISON")
    print(validation_metrics_df.round(3).to_string(index=False))
    print("\nSelected model:", selected_model_name)
    print("Selected by lowest held-out validation WAPE.")

    evaluation_df = validation_actual_df[
        ["date", "city", "orders"]
    ].merge(
        selected_prediction_df,
        on=["date", "city"],
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["orders", "predicted_orders"])

    city_metrics = []
    for city, group in evaluation_df.groupby("city"):
        absolute_errors = np.abs(group["orders"] - group["predicted_orders"])
        city_metrics.append({
            "city": city,
            "MAE": absolute_errors.mean(),
            "WAPE (%)": absolute_errors.sum() / group["orders"].sum() * 100,
            "Bias": (group["predicted_orders"] - group["orders"]).mean(),
        })

    city_metrics_df = pd.DataFrame(city_metrics).round(2)
    city_metrics_df.to_csv(
        OUTPUT_DIR / "forecast_city_metrics.csv",
        index=False,
    )

    # Refit selected ML model using every eligible historical row.
    selected_training_df = (
        enriched_model_df if selected_features == ENRICHED_MODEL_FEATURES
        else base_model_df
    )
    final_model = create_forecast_model(selected_features)
    final_model.fit(
        selected_training_df[selected_features],
        selected_training_df["orders"],
    )

    # For June 2026, no explicit promotion/holiday schedule is supplied.
    # The recursive forecaster therefore uses zero for those two flags,
    # and carries forward the latest known active-subscriber count.
    final_forecasts_df = recursive_forecast(
        model=final_model,
        history_df=forecast_data_df,
        start_date="2026-06-01",
        end_date="2026-06-28",
        feature_columns=selected_features,
        known_covariates_df=None,
    )
    final_forecasts_df.to_csv(
        OUTPUT_DIR / "orders_forecast.csv",
        index=False,
    )

    model_bundle = {
        "model": final_model,
        "model_features": selected_features,
        "model_name": selected_model_name,
        "selected_by": "lowest validation WAPE among ML candidates",
        "validation_metrics": validation_metrics_df.to_dict("records"),
        "future_covariate_assumptions": {
            "promotion_running": "0 when not supplied",
            "public_holiday": "0 when not supplied",
            "active_subscribers": "carry forward latest known value",
        },
    }
    joblib.dump(model_bundle, MODEL_DIR / "forecast_model.joblib")

    selection_df = pd.DataFrame([{
        "selected_model": selected_model_name,
        "selected_features": ", ".join(selected_features),
        "selection_metric": "WAPE (%)",
        "selection_value": float(
            ml_results.iloc[0]["WAPE (%)"]
        ),
        "future_promotion_default": 0,
        "future_public_holiday_default": 0,
        "subscriber_feature_assumption": "carry forward latest known value",
    }])
    selection_df.to_csv(
        OUTPUT_DIR / "forecast_model_selection.csv",
        index=False,
    )

    print("\nFinal forecast shape:", final_forecasts_df.shape)
    print(
        "Forecast dates:",
        final_forecasts_df["date"].min(),
        "to",
        final_forecasts_df["date"].max(),
    )
    print("Cities:", final_forecasts_df["city"].nunique())
    print("\nForecast and model metadata saved successfully.")


if __name__ == "__main__":
    run_forecasting()
