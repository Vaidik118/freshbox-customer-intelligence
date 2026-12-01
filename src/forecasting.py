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

MODEL_FEATURES = [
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

NUMERICAL_FEATURES = [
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


def prepare_forecasting_data():
    """
    Load cleaned daily orders and create calendar
    and historical lag features.
    """

    print("=" * 60)
    print("PHASE 4: FORECAST DATA PREPARATION")
    print("=" * 60)

    daily_df = pd.read_csv(
        PROCESSED_DATA_DIR / "daily_city_orders_cleaned.csv"
    )

    daily_df["date"] = pd.to_datetime(daily_df["date"])

    forecast_data_df = daily_df.sort_values(
        ["city", "date"]
    ).copy()

    print("Dataset shape:", forecast_data_df.shape)
    print("Number of cities:", forecast_data_df["city"].nunique())

    # Calendar features
    forecast_data_df["day_of_week"] = (
        forecast_data_df["date"].dt.dayofweek
    )

    forecast_data_df["day"] = (
        forecast_data_df["date"].dt.day
    )

    forecast_data_df["month"] = (
        forecast_data_df["date"].dt.month
    )

    forecast_data_df["is_weekend"] = (
        forecast_data_df["day_of_week"]
        .isin([5, 6])
        .astype(int)
    )

    forecast_data_df["week_of_year"] = (
        forecast_data_df["date"]
        .dt.isocalendar()
        .week.astype(int)
    )

    # Historical lag features
    for lag in [1, 7, 14, 28]:
        forecast_data_df[f"lag_{lag}"] = (
            forecast_data_df.groupby("city")["orders"]
            .shift(lag)
        )

    # Rolling averages using previous observations only
    forecast_data_df["rolling_mean_7"] = (
        forecast_data_df.groupby("city")["orders"]
        .transform(
            lambda s: s.shift(1).rolling(7, min_periods=7).mean()
        )
    )

    forecast_data_df["rolling_mean_28"] = (
        forecast_data_df.groupby("city")["orders"]
        .transform(
            lambda s: s.shift(1).rolling(28, min_periods=28).mean()
        )
    )

    # Remove rows with missing target or historical features
    model_df = forecast_data_df.dropna(
        subset=["orders"] + MODEL_FEATURES
    ).copy()

    print("\nOriginal dataset shape:", forecast_data_df.shape)
    print("Model dataset shape:", model_df.shape)
    print("Rows removed:", len(forecast_data_df) - len(model_df))

    return forecast_data_df, model_df


def create_forecast_model():
    """
    Create the original Random Forest forecasting pipeline.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "city_encoder",
                OneHotEncoder(handle_unknown="ignore"),
                ["city"],
            ),
            (
                "numeric",
                "passthrough",
                NUMERICAL_FEATURES,
            ),
        ]
    )

    forecast_model = Pipeline(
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

    return forecast_model


def recursive_forecast(
    model,
    history_df,
    start_date,
    end_date,
):
    """
    Generate recursive forecasts for all cities.
    Previous predictions become history for future days.
    """

    history_df = history_df.copy()
    history_df["date"] = pd.to_datetime(history_df["date"])

    cities = sorted(history_df["city"].unique())

    city_history = {}

    for city in cities:
        city_data = (
            history_df[history_df["city"] == city]
            .sort_values("date")
        )

        city_history[city] = city_data["orders"].tolist()

        if len(city_history[city]) < 28:
            raise ValueError(
                f"Not enough history for city: {city}"
            )

        if not np.isfinite(city_history[city][-28:]).all():
            raise ValueError(
                f"Missing orders in the latest 28 records for {city}"
            )

    forecast_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D",
    )

    forecasts = []

    for current_date in forecast_dates:

        daily_features = []

        for city in cities:

            history = city_history[city]

            row = {
                "city": city,
                "day_of_week": current_date.dayofweek,
                "day": current_date.day,
                "month": current_date.month,
                "is_weekend": int(
                    current_date.dayofweek in [5, 6]
                ),
                "week_of_year": int(
                    current_date.isocalendar().week
                ),
                "lag_1": history[-1],
                "lag_7": history[-7],
                "lag_14": history[-14],
                "lag_28": history[-28],
                "rolling_mean_7": np.mean(history[-7:]),
                "rolling_mean_28": np.mean(history[-28:]),
            }

            daily_features.append(row)

        daily_features_df = pd.DataFrame(daily_features)

        predictions = np.maximum(
            model.predict(daily_features_df[MODEL_FEATURES]),
            0,
        )

        for city, prediction in zip(cities, predictions):

            forecasts.append(
                {
                    "date": current_date,
                    "city": city,
                    "predicted_orders": prediction,
                }
            )

            city_history[city].append(prediction)

    return pd.DataFrame(forecasts)


def calculate_forecast_metrics(actual_df, prediction_df):
    """
    Calculate MAE and WAPE.
    """

    evaluation_df = actual_df[
        ["date", "city", "orders"]
    ].merge(
        prediction_df,
        on=["date", "city"],
        how="inner",
    ).dropna(
        subset=["orders", "predicted_orders"]
    )

    mae = mean_absolute_error(
        evaluation_df["orders"],
        evaluation_df["predicted_orders"],
    )

    total_actual = evaluation_df["orders"].sum()

    wape = (
        np.abs(
            evaluation_df["orders"]
            - evaluation_df["predicted_orders"]
        ).sum()
        / total_actual
    ) * 100

    return {
        "MAE": mae,
        "WAPE (%)": wape,
        "Evaluation Records": len(evaluation_df),
    }


def run_forecasting():
    """
    Train, evaluate, save the final model,
    and generate June 2026 city forecasts.
    """

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    forecast_data_df, model_df = prepare_forecasting_data()

    validation_start = pd.Timestamp("2026-05-04")
    validation_end = pd.Timestamp("2026-05-31")

    train_model_df = model_df[
        model_df["date"] < validation_start
    ].copy()

    validation_actual_df = forecast_data_df[
        (forecast_data_df["date"] >= validation_start)
        & (forecast_data_df["date"] <= validation_end)
    ].copy()

    print("\nTraining shape:", train_model_df.shape)
    print("Validation shape:", validation_actual_df.shape)

    # Train validation model
    forecast_model = create_forecast_model()

    forecast_model.fit(
        train_model_df[MODEL_FEATURES],
        train_model_df["orders"],
    )

    print("\nValidation model training completed.")

    # Recursive validation predictions
    validation_history_df = forecast_data_df[
        forecast_data_df["date"] < validation_start
    ].copy()

    validation_predictions_df = recursive_forecast(
        forecast_model,
        validation_history_df,
        validation_start,
        validation_end,
    )

    validation_metrics = calculate_forecast_metrics(
        validation_actual_df,
        validation_predictions_df,
    )

    # Seasonal naive baseline
    cities = sorted(forecast_data_df["city"].unique())

    baseline_history = {}

    for city in cities:
        city_data = forecast_data_df[
            (forecast_data_df["city"] == city)
            & (forecast_data_df["date"] < validation_start)
        ].sort_values("date")

        baseline_history[city] = city_data["orders"].tolist()

    baseline_predictions = []

    validation_dates = pd.date_range(
        validation_start,
        validation_end,
        freq="D",
    )

    for current_date in validation_dates:

        for city in cities:

            history = baseline_history[city]
            prediction = history[-7]

            baseline_predictions.append(
                {
                    "date": current_date,
                    "city": city,
                    "predicted_orders": prediction,
                }
            )

            baseline_history[city].append(prediction)

    baseline_predictions_df = pd.DataFrame(
        baseline_predictions
    )

    baseline_metrics = calculate_forecast_metrics(
        validation_actual_df,
        baseline_predictions_df,
    )

    # Save validation results
    validation_predictions_df.to_csv(
        OUTPUT_DIR / "forecast_validation_predictions.csv",
        index=False,
    )

    validation_metrics_df = pd.DataFrame(
        [
            {"Model": "Random Forest", **validation_metrics},
            {"Model": "Seasonal Naive", **baseline_metrics},
        ]
    )

    validation_metrics_df.to_csv(
        OUTPUT_DIR / "forecast_validation_metrics.csv",
        index=False,
    )

    # City-level evaluation
    evaluation_df = validation_actual_df[
        ["date", "city", "orders"]
    ].merge(
        validation_predictions_df,
        on=["date", "city"],
        how="inner",
    ).dropna(
        subset=["orders", "predicted_orders"]
    )

    city_metrics = []

    for city, group in evaluation_df.groupby("city"):

        absolute_errors = np.abs(
            group["orders"] - group["predicted_orders"]
        )

        city_metrics.append(
            {
                "city": city,
                "MAE": absolute_errors.mean(),
                "WAPE (%)": (
                    absolute_errors.sum()
                    / group["orders"].sum()
                ) * 100,
                "Bias": (
                    group["predicted_orders"]
                    - group["orders"]
                ).mean(),
            }
        )

    city_metrics_df = pd.DataFrame(city_metrics).round(2)

    city_metrics_df.to_csv(
        OUTPUT_DIR / "forecast_city_metrics.csv",
        index=False,
    )

    print("\nValidation results:")
    print(validation_metrics_df.round(2).to_string(index=False))

    # Train final model using all available model records
    final_model = create_forecast_model()

    final_model.fit(
        model_df[MODEL_FEATURES],
        model_df["orders"],
    )

    print("\nFinal model training completed.")

    # Generate June 2026 forecasts
    final_forecasts_df = recursive_forecast(
        final_model,
        forecast_data_df,
        "2026-06-01",
        "2026-06-28",
    )

    final_forecasts_df.to_csv(
        OUTPUT_DIR / "orders_forecast.csv",
        index=False,
    )

    # Save final model and metadata
    model_bundle = {
        "model": final_model,
        "model_features": MODEL_FEATURES,
        "model_name": "RandomForestRegressor",
        "validation_mae": validation_metrics["MAE"],
        "validation_wape": validation_metrics["WAPE (%)"],
    }

    joblib.dump(
        model_bundle,
        MODEL_DIR / "forecast_model.joblib",
    )

    print("\nFinal forecast shape:", final_forecasts_df.shape)
    print(
        "Forecast dates:",
        final_forecasts_df["date"].min(),
        "to",
        final_forecasts_df["date"].max(),
    )
    print("Cities:", final_forecasts_df["city"].nunique())
    print("\nForecast saved successfully.")
    print("Model saved successfully.")


if __name__ == "__main__":
    run_forecasting()
