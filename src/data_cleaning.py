from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def clean_customers():
    """
    Reproduce the customer dataset cleaning steps
    from the original FreshBox Phase 1 notebook.
    """

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load raw customer data
    customers_df = pd.read_csv(RAW_DATA_DIR / "customers.csv")

    # Create a separate cleaned copy
    customers_clean_df = customers_df.copy()

    # Age band standardization
    customers_clean_df["age_band"] = (
        customers_clean_df["age_band"]
        .astype("string")
        .str.strip()
    )

    # Plan type standardization
    customers_clean_df["plan_type"] = (
        customers_clean_df["plan_type"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    plan_mapping = {
        "2": "2 Meals",
        "2 meals": "2 Meals",
        "two meals": "2 Meals",
        "3": "3 Meals",
        "3 meals": "3 Meals",
        "three meals": "3 Meals",
        "4": "4 Meals",
        "4 meals": "4 Meals",
        "four meals": "4 Meals",
    }

    customers_clean_df["plan_type"] = (
        customers_clean_df["plan_type"].replace(plan_mapping)
    )

    # Diet preference standardization
    customers_clean_df["diet_preference"] = (
        customers_df["diet_preference"]
        .str.strip()
        .str.title()
    )

    # Acquisition channel standardization
    customers_clean_df["acquisition_channel"] = (
        customers_clean_df["acquisition_channel"]
        .astype("string")
        .str.strip()
    )

    # City standardization
    customers_clean_df["city"] = (
        customers_df["city"]
        .str.strip()
        .str.title()
    )

    # Household size status
    customers_clean_df["household_size_status"] = np.where(
        customers_df["household_size"] == 99,
        "Unknown",
        "Valid",
    )

    # Signup date conversion
    customers_clean_df["signup_date"] = pd.to_datetime(
        customers_clean_df["signup_date"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    # Signup date validation
    customers_clean_df["signup_date_status"] = np.where(
        customers_clean_df["signup_date"].isna()
        | customers_clean_df["signup_date"].isin([
            pd.Timestamp("1900-01-01"),
            pd.Timestamp("2099-12-31"),
        ])
        | (
            customers_clean_df["signup_date"]
            > pd.Timestamp("2026-03-31")
        ),
        "Suspicious",
        "Valid",
    )

    # Customer ID standardization
    customers_clean_df["customer_id"] = (
        customers_clean_df["customer_id"]
        .astype("string")
        .str.strip()
    )

    # Convert categorical columns to category dtype
    categorical_columns = [
        "city",
        "city_tier",
        "age_band",
        "acquisition_channel",
        "plan_type",
        "diet_preference",
        "household_size_status",
        "signup_date_status",
    ]

    customers_clean_df[categorical_columns] = (
        customers_clean_df[categorical_columns].astype("category")
    )

    # Export cleaned dataset
    output_path = PROCESSED_DATA_DIR / "customers_cleaned.csv"

    customers_clean_df.to_csv(output_path, index=False)

    # Validation summary
    print("=" * 50)
    print("CUSTOMER DATA CLEANING COMPLETED")
    print("=" * 50)

    print("Dataset shape:", customers_clean_df.shape)

    print("\nMissing values:")
    print(customers_clean_df.isna().sum())

    print(
        "\nDuplicate customer IDs:",
        customers_clean_df["customer_id"].duplicated().sum(),
    )

    print("\nHousehold size status:")
    print(customers_clean_df["household_size_status"].value_counts())

    print("\nSignup date status:")
    print(customers_clean_df["signup_date_status"].value_counts())

    print("\nSaved to:", output_path)

    return customers_clean_df


if __name__ == "__main__":
    clean_customers()


def clean_monthly_activity():
    """
    Reproduce the monthly activity cleaning steps
    from the original FreshBox Phase 1 notebook.
    """

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw monthly activity data
    monthly_raw_df = pd.read_csv(
        RAW_DATA_DIR / "monthly_activity.csv"
    )

    monthly_clean_df = monthly_raw_df.copy()

    # 2. Remove exact duplicate rows
    monthly_clean_df = monthly_clean_df.drop_duplicates()

    # 3. Convert last login date to datetime
    monthly_clean_df["last_login_date"] = pd.to_datetime(
        monthly_clean_df["last_login_date"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    # 4. Identify login dates outside expected date range
    login_date_range_mask = (
        (monthly_clean_df["last_login_date"] < "2025-01-01")
        | (monthly_clean_df["last_login_date"] > "2026-02-28")
    )

    # Create login date status
    monthly_clean_df["last_login_date_status"] = "Valid"

    monthly_clean_df.loc[
        monthly_clean_df["last_login_date"].isna(),
        "last_login_date_status",
    ] = "Missing"

    monthly_clean_df.loc[
        login_date_range_mask,
        "last_login_date_status",
    ] = "Out of Range"

    # 5. Identify login dates despite zero app sessions
    zero_session_login_mask = (
        (monthly_clean_df["app_sessions"] == 0)
        & (monthly_clean_df["last_login_date"].notna())
    )

    monthly_clean_df["last_login_date_zero_session_flag"] = "No"

    monthly_clean_df.loc[
        zero_session_login_mask,
        "last_login_date_zero_session_flag",
    ] = "Yes"

    # 6. Identify login month mismatches
    activity_month = (
        pd.Period("2025-01", freq="M")
        + monthly_clean_df["month"]
        - 1
    )

    login_month = (
        monthly_clean_df["last_login_date"].dt.to_period("M")
    )

    login_month_mismatch_mask = (
        monthly_clean_df["last_login_date"].notna()
        & (login_month != activity_month)
    )

    monthly_clean_df["login_month_mismatch_flag"] = "No"

    monthly_clean_df.loc[
        login_month_mismatch_mask,
        "login_month_mismatch_flag",
    ] = "Yes"

    # 7. Validate delivery delays
    negative_delays_mask = (
        monthly_clean_df["delivery_delays"] < 0
    )

    monthly_clean_df["delivery_delays_status"] = "Valid"

    monthly_clean_df.loc[
        negative_delays_mask,
        "delivery_delays_status",
    ] = "Invalid"

    # 8. Flag unusually high app sessions
    high_sessions_mask = (
        monthly_clean_df["app_sessions"] > 40
    )

    monthly_clean_df["high_sessions_flag"] = "No"

    monthly_clean_df.loc[
        high_sessions_mask,
        "high_sessions_flag",
    ] = "Yes"

    # 9. Identify order value outliers using IQR
    Q1 = monthly_clean_df["order_value_inr"].quantile(0.25)
    Q3 = monthly_clean_df["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    order_value_mask = (
        (monthly_clean_df["order_value_inr"] < lower_bound)
        | (monthly_clean_df["order_value_inr"] > upper_bound)
    )

    monthly_clean_df["order_value_status"] = np.where(
        order_value_mask,
        "Outlier - Review",
        "Within IQR Range",
    )

    # 10. Identify discount outliers using IQR
    Q1 = monthly_clean_df["discount_used_inr"].quantile(0.25)
    Q3 = monthly_clean_df["discount_used_inr"].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    discount_outlier_mask = (
        (monthly_clean_df["discount_used_inr"] < lower_bound)
        | (monthly_clean_df["discount_used_inr"] > upper_bound)
    )

    monthly_clean_df["discount_used_status"] = "Within IQR Range"

    monthly_clean_df.loc[
        discount_outlier_mask,
        "discount_used_status",
    ] = "Outlier - Review"

    # 11. Identify missing average ratings
    monthly_clean_df["avg_rating_missing_flag"] = "No"

    monthly_clean_df.loc[
        monthly_clean_df["avg_rating"].isna(),
        "avg_rating_missing_flag",
    ] = "Yes"

    # 12. Export cleaned dataset
    output_path = (
        PROCESSED_DATA_DIR / "monthly_activity_cleaned.csv"
    )

    monthly_clean_df.to_csv(output_path, index=False)

    # 13. Validation summary
    print("=" * 55)
    print("MONTHLY ACTIVITY DATA CLEANING COMPLETED")
    print("=" * 55)

    print("\nOriginal dataset shape:", monthly_raw_df.shape)
    print("Cleaned dataset shape:", monthly_clean_df.shape)

    print(
        "\nExact duplicate rows removed:",
        len(monthly_raw_df) - len(monthly_clean_df),
    )

    print(
        "\nRemaining exact duplicates:",
        monthly_clean_df.duplicated().sum(),
    )

    print("\nLast login date status:")
    print(monthly_clean_df["last_login_date_status"].value_counts())

    print("\nZero-session login flag:")
    print(
        monthly_clean_df[
            "last_login_date_zero_session_flag"
        ].value_counts()
    )

    print("\nLogin month mismatch flag:")
    print(
        monthly_clean_df[
            "login_month_mismatch_flag"
        ].value_counts()
    )

    print("\nDelivery delays status:")
    print(
        monthly_clean_df["delivery_delays_status"].value_counts()
    )

    print("\nHigh app sessions flag:")
    print(monthly_clean_df["high_sessions_flag"].value_counts())

    print("\nOrder value status:")
    print(monthly_clean_df["order_value_status"].value_counts())

    print("\nDiscount status:")
    print(monthly_clean_df["discount_used_status"].value_counts())

    print("\nAverage rating missing flag:")
    print(
        monthly_clean_df[
            "avg_rating_missing_flag"
        ].value_counts()
    )

    print("\nMissing values:")
    print(monthly_clean_df.isna().sum())

    print("\nSaved to:", output_path)

    return monthly_clean_df


def audit_labels():
    """
    Reproduce the labels dataset audit
    from the original FreshBox Phase 1 notebook.

    The original notebook only investigates this dataset.
    It does not modify or export it.
    """

    labels_df = pd.read_csv(
        RAW_DATA_DIR / "labels_train.csv"
    )

    print("=" * 50)
    print("LABELS DATASET AUDIT")
    print("=" * 50)

    print("\nDataset shape:")
    print(labels_df.shape)

    print("\nColumns:")
    print(labels_df.columns.tolist())

    print("\nMissing values:")
    print(labels_df.isnull().sum())

    print("\nDuplicate rows:")
    print(labels_df.duplicated().sum())

    print("\nDuplicate customer-month combinations:")
    print(
        labels_df.duplicated(
            subset=["customer_id", "snapshot_month"]
        ).sum()
    )

    print("\nAvailable snapshot months:")
    print(sorted(labels_df["snapshot_month"].unique()))

    print("\nMinimum snapshot month:")
    print(labels_df["snapshot_month"].min())

    print("\nMaximum snapshot month:")
    print(labels_df["snapshot_month"].max())

    print("\nChurn target values:")
    print(sorted(labels_df["churned_next_month"].unique()))

    print("\nChurn target distribution:")
    print(labels_df["churned_next_month"].value_counts())

    print("\nFinal dataset shape:", labels_df.shape)

    return labels_df
def clean_daily_city_orders():
    """
    Clean daily city orders by following
    the original FreshBox Phase 1 notebook.
    """

    daily_raw_df = pd.read_csv(
        RAW_DATA_DIR / "daily_city_orders.csv"
    )

    daily_df = daily_raw_df.copy()

    print("=" * 50)
    print("DAILY CITY ORDERS CLEANING")
    print("=" * 50)

    print("\nOriginal dataset shape:")
    print(daily_df.shape)

    # Convert date column to datetime
    daily_df["date"] = pd.to_datetime(
        daily_df["date"],
        errors="coerce"
    )

    # Remove exact duplicate rows
    original_rows = len(daily_df)

    daily_df = daily_df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(daily_df)

    print("\nExact duplicate rows removed:")
    print(duplicates_removed)

    # Identify missing dates for Kochi
    kochi_dates = daily_df[
        daily_df["city"] == "Kochi"
    ]["date"]

    all_dates = daily_df["date"].unique()

    missing_kochi_dates = []

    for date in all_dates:
        if date not in kochi_dates.values:
            missing_kochi_dates.append(date)

    print("\nMissing dates for Kochi:")
    print(len(missing_kochi_dates))

    # Create missing Kochi records
    missing_rows = pd.DataFrame({
        "date": missing_kochi_dates,
        "city": "Kochi"
    })

    daily_df = pd.concat(
        [daily_df, missing_rows],
        ignore_index=True
    )

    # Sort records
    daily_df = daily_df.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)

    # Identify artificially created missing records
    daily_df["missing_record_flag"] = "No"

    daily_df.loc[
        daily_df["orders"].isna(),
        "missing_record_flag"
    ] = "Yes"

    # Validation
    print("\nFinal dataset shape:")
    print(daily_df.shape)

    print("\nCity count:")
    print(daily_df["city"].nunique())

    print("\nCities:")
    print(sorted(daily_df["city"].unique()))

    print("\nMissing record distribution:")
    print(daily_df["missing_record_flag"].value_counts())

    print("\nMissing values:")
    print(daily_df.isnull().sum())

    print("\nNegative orders:")
    print((daily_df["orders"] < 0).sum())

    print("\nZero orders:")
    print((daily_df["orders"] == 0).sum())

    print("\nDuplicate city-date combinations:")
    print(
        daily_df.duplicated(
            subset=["city", "date"]
        ).sum()
    )

    # Export cleaned dataset
    output_path = (
        PROCESSED_DATA_DIR / "daily_city_orders_cleaned.csv"
    )

    daily_df.to_csv(output_path, index=False)

    print("\nSaved to:")
    print(output_path)

    return daily_df
def clean_test_features():
    """
    Clean test features by following
    the original FreshBox Phase 1 notebook.
    """

    test_raw_df = pd.read_csv(
        RAW_DATA_DIR / "test_features.csv"
    )

    test_df = test_raw_df.copy()

    print("=" * 50)
    print("TEST FEATURES CLEANING")
    print("=" * 50)

    print("\nOriginal dataset shape:")
    print(test_df.shape)

    # Convert last login date to datetime
    test_df["last_login_date"] = pd.to_datetime(
        test_df["last_login_date"],
        errors="coerce"
    )

    # Investigate login dates
    future_login_dates = test_df[
        test_df["last_login_date"] > pd.Timestamp("2026-03-31")
    ]

    historical_login_dates = test_df[
        test_df["last_login_date"] < pd.Timestamp("2026-03-01")
    ]

    login_date_mismatch = test_df[
        test_df["last_login_date"].notna()
        & (
            (test_df["last_login_date"] < pd.Timestamp("2026-03-01"))
            | (test_df["last_login_date"] > pd.Timestamp("2026-03-31"))
        )
    ]

    print("\nFuture login date records:")
    print(len(future_login_dates))

    print("\nHistorical login date records:")
    print(len(historical_login_dates))

    print("\nLogin date mismatch records:")
    print(len(login_date_mismatch))

    # Create login date status
    test_df["last_login_date_status"] = "Valid"

    test_df.loc[
        test_df["last_login_date"].notna()
        & (
            (test_df["last_login_date"] < pd.Timestamp("2026-03-01"))
            | (test_df["last_login_date"] > pd.Timestamp("2026-03-31"))
        ),
        "last_login_date_status"
    ] = "Mismatch"

    test_df.loc[
        test_df["last_login_date"].isna(),
        "last_login_date_status"
    ] = "Missing"

    # Create average rating missing flag
    test_df["avg_rating_missing_flag"] = "No"

    test_df.loc[
        test_df["avg_rating"].isna(),
        "avg_rating_missing_flag"
    ] = "Yes"

    # Validation
    print("\nLogin date status:")
    print(test_df["last_login_date_status"].value_counts())

    print("\nMonth values:")
    print(sorted(test_df["month"].unique()))

    print("\nDuplicate rows:")
    print(test_df.duplicated().sum())

    print("\nDuplicate customer IDs:")
    print(test_df["customer_id"].duplicated().sum())

    print("\nNegative orders:")
    print((test_df["orders"] < 0).sum())

    print("\nZero-order records:")
    zero_orders = test_df[test_df["orders"] == 0]
    print(len(zero_orders))

    print("\nZero-order records with non-zero order value:")
    print((zero_orders["order_value_inr"] != 0).sum())

    print("\nNegative order values:")
    print((test_df["order_value_inr"] < 0).sum())

    print("\nOrder values above ₹10,000:")
    print((test_df["order_value_inr"] > 10000).sum())

    print("\nNegative discounts:")
    print((test_df["discount_used_inr"] < 0).sum())

    print("\nZero-order records with discounts:")
    print((zero_orders["discount_used_inr"] > 0).sum())

    print("\nNegative skipped weeks:")
    print((test_df["skipped_weeks"] < 0).sum())

    print("\nMissing skipped weeks:")
    print(test_df["skipped_weeks"].isna().sum())

    print("\nMissing average ratings:")
    print(test_df["avg_rating"].isna().sum())

    print("\nAverage rating missing flag:")
    print(test_df["avg_rating_missing_flag"].value_counts())

    print("\nNegative support tickets:")
    print((test_df["support_tickets"] < 0).sum())

    print("\nMissing delivery delays:")
    print(test_df["delivery_delays"].isna().sum())

    print("\nNegative payment failures:")
    print((test_df["payment_failures"] < 0).sum())

    print("\nMissing payment failures:")
    print(test_df["payment_failures"].isna().sum())

    print("\nFinal dataset shape:")
    print(test_df.shape)

    print("\nFinal missing values:")
    print(test_df.isnull().sum())

    # Export cleaned dataset
    output_path = (
        PROCESSED_DATA_DIR / "test_features_cleaned.csv"
    )

    test_df.to_csv(output_path, index=False)

    print("\nSaved to:")
    print(output_path)

    return test_df
