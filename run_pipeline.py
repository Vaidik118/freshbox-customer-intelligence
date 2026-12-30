from pathlib import Path

import pandas as pd

from src.data_cleaning import (
    clean_customers,
    clean_monthly_activity,
    audit_labels,
    clean_daily_city_orders,
    clean_test_features
)

from src.segmentation import (
    run_kmeans_experiments,
    build_customer_personas,
    check_clustering_stability
)

from src.churn_prediction import (
    prepare_churn_data,
    train_and_evaluate_models,
    generate_month15_predictions
)

from src.forecasting import run_forecasting

from src.retention import run_retention_analysis


PROJECT_ROOT = Path(__file__).resolve().parent


def run_pipeline():

    print("\n" + "=" * 65)
    print("FRESHBOX CUSTOMER INTELLIGENCE - COMPLETE ML PIPELINE")
    print("=" * 65)

    # ---------------------------------------------
    # PHASE 1: DATA CLEANING
    # ---------------------------------------------

    print("\nPHASE 1: DATA CLEANING")

    clean_customers()
    clean_monthly_activity()
    audit_labels()
    clean_daily_city_orders()
    clean_test_features()

    print("\nPHASE 1 COMPLETED")

    # ---------------------------------------------
    # PHASE 2: CUSTOMER SEGMENTATION
    # ---------------------------------------------

    print("\nPHASE 2: CUSTOMER SEGMENTATION")

    run_kmeans_experiments()
    build_customer_personas()
    check_clustering_stability()

    print("\nPHASE 2 COMPLETED")

    # ---------------------------------------------
    # PHASE 3: CHURN PREDICTION
    # ---------------------------------------------

    print("\nPHASE 3: CHURN PREDICTION")

    churn_data = prepare_churn_data()

    model_results = train_and_evaluate_models(
        churn_data
    )

    generate_month15_predictions(
        churn_data,
        model_results
    )

    # Create the exact Phase 3 submission file
    predictions_df = pd.read_csv(
        PROJECT_ROOT / "outputs" / "month15_churn_predictions.csv"
    )

    churn_test_df = predictions_df[
        ["customer_id", "churn_probability"]
    ].copy()

    assert len(churn_test_df) == 8763
    assert churn_test_df["customer_id"].is_unique
    assert churn_test_df["churn_probability"].between(0, 1).all()
    assert churn_test_df.isnull().sum().sum() == 0

    churn_test_df.to_csv(
        PROJECT_ROOT / "churn_test.csv",
        index=False
    )

    print("Created churn_test.csv:", churn_test_df.shape)

    print("\nPHASE 3 COMPLETED")

    # ---------------------------------------------
    # PHASE 4: ORDER FORECASTING
    # ---------------------------------------------

    print("\nPHASE 4: ORDER FORECASTING")

    run_forecasting()

    print("\nPHASE 4 COMPLETED")

    # ---------------------------------------------
    # PHASE 5: RETENTION STRATEGY
    # ---------------------------------------------

    print("\nPHASE 5: RETENTION STRATEGY")

    run_retention_analysis(
        churn_data,
        model_results
    )

    print("\nPHASE 5 COMPLETED")

    # ---------------------------------------------
    # FINAL OUTPUT VALIDATION
    # ---------------------------------------------

    required_files = [
        "data/processed/customers_cleaned.csv",
        "data/processed/monthly_activity_cleaned.csv",
        "data/processed/daily_city_orders_cleaned.csv",
        "data/processed/test_features_cleaned.csv",
        "outputs/customer_segments_final.csv",
        "outputs/customer_personas.csv",
        "outputs/kmeans_evaluation.csv",
        "outputs/kmeans_stability.csv",
        "outputs/kmeans_quality_k5.csv",
        "outputs/month15_churn_predictions.csv",
        "outputs/churn_calibration_metrics.csv",
        "outputs/churn_calibration_bins.csv",
        "churn_test.csv",
        "outputs/orders_forecast.csv",
        "outputs/forecast_validation_metrics.csv",
        "outputs/forecast_model_selection.csv",
        "outputs/voucher_list.csv",
        "outputs/historical_retention_evaluation.csv",
        "models/final_churn_model.joblib",
        "models/forecast_model.joblib"
    ]

    missing_files = []

    for file_name in required_files:

        file_path = PROJECT_ROOT / file_name

        if not file_path.exists():
            missing_files.append(file_name)

    if missing_files:

        print("\nPIPELINE OUTPUT VALIDATION FAILED")

        for file_name in missing_files:
            print("Missing:", file_name)

        raise FileNotFoundError(
            "Some required pipeline outputs are missing."
        )

    print("\n" + "=" * 65)
    print("FRESHBOX PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nAll five phases executed.")
    print("All required output files verified.")
    print("\nProject location:", PROJECT_ROOT)


if __name__ == "__main__":
    run_pipeline()
