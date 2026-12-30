import numpy as np
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Phase 5 business assumptions
VOUCHER_COST = 200
VOUCHER_EFFECTIVENESS = 0.30
RETENTION_MONTHS = 6
PROFIT_MARGIN = 0.25
MONTHLY_BUDGET = 200000

MAX_VOUCHERS = MONTHLY_BUDGET // VOUCHER_COST


def prepare_retention_decision_dataset():
    """
    Join Month 15 churn predictions with customer
    order values and calculate expected retention value.
    """

    print("\n" + "=" * 60)
    print("PHASE 5: RETENTION DECISION DATA PREPARATION")
    print("=" * 60)

    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test_features_cleaned.csv"
    )

    predictions_df = pd.read_csv(
        OUTPUT_DIR / "month15_churn_predictions.csv"
    )

    print("Test dataset shape:", test_df.shape)
    print("Prediction dataset shape:", predictions_df.shape)

    # Check customer IDs
    if test_df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs in test dataset.")

    if predictions_df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs in prediction dataset.")

    # Join customer order values with churn probabilities
    retention_df = test_df[
        ["customer_id", "month", "order_value_inr"]
    ].merge(
        predictions_df[
            ["customer_id", "churn_probability"]
        ],
        on="customer_id",
        how="inner",
        validate="one_to_one"
    )

    if len(retention_df) != len(test_df):
        raise ValueError(
            "Some test customers are missing churn predictions."
        )

    # Check required numeric values
    if retention_df[
        ["order_value_inr", "churn_probability"]
    ].isnull().any().any():
        raise ValueError("Missing values in retention decision data.")

    if not retention_df["churn_probability"].between(0, 1).all():
        raise ValueError("Invalid churn probabilities detected.")

    # Calculate estimated customer value
    retention_df["monthly_profit"] = (
        retention_df["order_value_inr"] * PROFIT_MARGIN
    )

    retention_df["expected_retained_profit"] = (
        retention_df["churn_probability"]
        * VOUCHER_EFFECTIVENESS
        * RETENTION_MONTHS
        * retention_df["monthly_profit"]
    )

    retention_df["expected_net_value"] = (
        retention_df["expected_retained_profit"]
        - VOUCHER_COST
    )

    retention_df.to_csv(
        OUTPUT_DIR / "retention_decisions.csv",
        index=False
    )

    print("\nRetention decision dataset:", retention_df.shape)

    print(
        "Customers with positive expected net value:",
        (retention_df["expected_net_value"] > 0).sum()
    )

    print(
        "Customers with non-positive expected net value:",
        (retention_df["expected_net_value"] <= 0).sum()
    )

    print("\nSaved retention_decisions.csv")

    return retention_df


def select_voucher_customers(retention_df):
    """
    Select customers with positive expected net value
    and rank them within the available voucher budget.
    """

    print("\n" + "=" * 60)
    print("PHASE 5: VOUCHER CUSTOMER SELECTION")
    print("=" * 60)

    # Keep only positive-net-value customers
    eligible_df = retention_df[
        retention_df["expected_net_value"] > 0
    ].copy()

    # Rank by expected net value
    eligible_df = eligible_df.sort_values(
        "expected_net_value",
        ascending=False
    ).reset_index(drop=True)

    # Select customers within budget
    selection_df = eligible_df.head(
        MAX_VOUCHERS
    ).copy()

    selection_df.insert(
        0,
        "selection_rank",
        range(1, len(selection_df) + 1)
    )

    total_vouchers = len(selection_df)
    total_cost = total_vouchers * VOUCHER_COST
    remaining_budget = MONTHLY_BUDGET - total_cost

    # Save eligible and selected customer details
    eligible_df.to_csv(
        OUTPUT_DIR / "eligible_retention_customers.csv",
        index=False
    )

    selection_df.to_csv(
        OUTPUT_DIR / "voucher_selection_details.csv",
        index=False
    )

    # Final submission file: customer IDs only
    voucher_list_df = selection_df[
        ["customer_id"]
    ].copy()

    voucher_list_df.to_csv(
        OUTPUT_DIR / "voucher_list.csv",
        index=False
    )

    print("Eligible customers:", len(eligible_df))
    print("Selected customers:", total_vouchers)
    print("Voucher cost per customer: ₹", VOUCHER_COST)
    print("Total voucher cost: ₹", total_cost)
    print("Remaining budget: ₹", remaining_budget)

    print("\nTop 10 selected customers:")
    print(selection_df.head(10).to_string(index=False))

    print("\nVoucher list validation:")
    print("Shape:", voucher_list_df.shape)
    print("Unique customers:", voucher_list_df["customer_id"].nunique())
    print("Duplicate customers:", voucher_list_df["customer_id"].duplicated().sum())

    assert total_cost <= MONTHLY_BUDGET
    assert voucher_list_df["customer_id"].is_unique

    print("\nVoucher selection validation passed.")

    return eligible_df, selection_df


def run_sensitivity_analysis(retention_df, selection_df):
    """
    Check how voucher eligibility and selection change
    under different effectiveness assumptions.
    """

    print("\n" + "=" * 60)
    print("PHASE 5: SENSITIVITY ANALYSIS")
    print("=" * 60)

    base_selected_ids = set(selection_df["customer_id"])

    sensitivity_results = []

    for effectiveness in [0.10, 0.20, 0.30, 0.40, 0.50]:

        scenario_df = retention_df.copy()

        scenario_df["expected_retained_profit"] = (
            scenario_df["churn_probability"]
            * effectiveness
            * RETENTION_MONTHS
            * scenario_df["monthly_profit"]
        )

        scenario_df["expected_net_value"] = (
            scenario_df["expected_retained_profit"]
            - VOUCHER_COST
        )

        eligible_df = scenario_df[
            scenario_df["expected_net_value"] > 0
        ].sort_values(
            "expected_net_value",
            ascending=False
        )

        selected_df = eligible_df.head(MAX_VOUCHERS)

        scenario_ids = set(selected_df["customer_id"])

        overlap = (
            len(scenario_ids.intersection(base_selected_ids))
            / max(len(base_selected_ids), 1)
            * 100
        )

        sensitivity_results.append({
            "Effectiveness (%)": effectiveness * 100,
            "Eligible Customers": len(eligible_df),
            "Selected Customers": len(selected_df),
            "Budget Used (₹)": len(selected_df) * VOUCHER_COST,
            "Overlap with Base List (%)": round(overlap, 2),
            "Expected Net Value (₹)": round(
                selected_df["expected_net_value"].sum(), 2
            )
        })

    sensitivity_df = pd.DataFrame(sensitivity_results)

    sensitivity_df.to_csv(
        OUTPUT_DIR / "retention_sensitivity.csv",
        index=False
    )

    print(sensitivity_df.round(2).to_string(index=False))

    print("\nSaved retention_sensitivity.csv")

    return sensitivity_df


def evaluate_historical_retention(churn_data, model_results):
    """
    Evaluate the voucher strategy using out-of-sample
    Month 14 churn probabilities and actual churn labels.
    """

    print("\n" + "=" * 60)
    print("PHASE 5: HISTORICAL RETENTION EVALUATION")
    print("=" * 60)

    X_test = churn_data["X_test"]
    y_test = churn_data["y_test"]
    churn_data_df = churn_data["churn_data_df"]

    calibrated_model = model_results.get("calibrated_model")
    if calibrated_model is None:
        raise ValueError(
            "Calibrated churn model is missing from model_results. "
            "Run the updated temporal calibration workflow first."
        )

    # Recover the original Month 14 test records
    historical_test_df = churn_data_df.loc[
        X_test.index
    ].copy()

    # Verify index and target alignment
    if not np.array_equal(
        historical_test_df["churned_next_month"].values,
        y_test.values
    ):
        raise ValueError("Historical target alignment failed.")

    if not historical_test_df["month"].eq(14).all():
        raise ValueError("Historical test data is not Month 14.")

    # Generate out-of-sample calibrated churn probabilities.
    # The calibrator was fit on Month 12; Month 14 remains its
    # untouched evaluation/retention-analysis period.
    positive_class_index = list(calibrated_model.classes_).index(1)

    month14_probabilities = calibrated_model.predict_proba(
        X_test
    )[:, positive_class_index]

    historical_df = historical_test_df[
        [
            "customer_id",
            "order_value_inr",
            "churned_next_month"
        ]
    ].copy()

    historical_df["churn_probability"] = month14_probabilities

    # Calculate expected customer value
    historical_df["monthly_profit"] = (
        historical_df["order_value_inr"] * PROFIT_MARGIN
    )

    historical_df["expected_retained_profit"] = (
        historical_df["churn_probability"]
        * VOUCHER_EFFECTIVENESS
        * RETENTION_MONTHS
        * historical_df["monthly_profit"]
    )

    historical_df["expected_net_value"] = (
        historical_df["expected_retained_profit"]
        - VOUCHER_COST
    )

    # Select historically eligible customers
    eligible_df = historical_df[
        historical_df["expected_net_value"] > 0
    ].copy()

    selected_df = eligible_df.sort_values(
        "expected_net_value",
        ascending=False
    ).head(MAX_VOUCHERS).copy()

    selected_count = len(selected_df)

    # Estimate retained profit among actual churners
    selected_df["estimated_retained_profit_actual"] = (
        selected_df["churned_next_month"]
        * VOUCHER_EFFECTIVENESS
        * RETENTION_MONTHS
        * selected_df["monthly_profit"]
    )

    estimated_retained_profit = (
        selected_df["estimated_retained_profit_actual"].sum()
    )

    voucher_spend = selected_count * VOUCHER_COST

    estimated_net_value = (
        estimated_retained_profit - voucher_spend
    )

    # Random allocation benchmark: 500 simulations
    random_net_values = []

    for seed in range(500):

        random_sample = historical_df.sample(
            n=selected_count,
            random_state=seed
        )

        random_retained_profit = (
            random_sample["churned_next_month"]
            * VOUCHER_EFFECTIVENESS
            * RETENTION_MONTHS
            * random_sample["monthly_profit"]
        ).sum()

        random_net_values.append(
            random_retained_profit - voucher_spend
        )

    random_average_net_value = np.mean(random_net_values)

    # Save historical evaluation outputs
    historical_df.to_csv(
        OUTPUT_DIR / "historical_retention_decisions.csv",
        index=False
    )

    selected_df.to_csv(
        OUTPUT_DIR / "historical_voucher_selection.csv",
        index=False
    )

    pd.DataFrame({
        "random_net_value": random_net_values
    }).to_csv(
        OUTPUT_DIR / "historical_random_benchmark.csv",
        index=False
    )

    summary = {
        "Historical Customers": len(historical_df),
        "Eligible Customers": len(eligible_df),
        "Selected Customers": selected_count,
        "Actual Churners Selected": int(
            selected_df["churned_next_month"].sum()
        ),
        "Selected Churn Rate (%)": (
            selected_df["churned_next_month"].mean() * 100
            if selected_count else 0
        ),
        "Overall Month 14 Churn Rate (%)": (
            historical_df["churned_next_month"].mean() * 100
        ),
        "Estimated Retained Profit (₹)": estimated_retained_profit,
        "Voucher Spend (₹)": voucher_spend,
        "Estimated Net Value (₹)": estimated_net_value,
        "Average Random Net Value (₹)": random_average_net_value,
        "Advantage Over Random (₹)": (
            estimated_net_value - random_average_net_value
        )
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        OUTPUT_DIR / "historical_retention_evaluation.csv",
        index=False
    )

    print("Historical customers:", len(historical_df))
    print("Eligible customers:", len(eligible_df))
    print("Selected customers:", selected_count)
    print(
        "Actual churners selected:",
        summary["Actual Churners Selected"]
    )
    print(
        "Selected customer churn rate:",
        round(summary["Selected Churn Rate (%)"], 2),
        "%"
    )
    print(
        "Overall Month 14 churn rate:",
        round(summary["Overall Month 14 Churn Rate (%)"], 2),
        "%"
    )

    print("\nEstimated retained profit: ₹",
          round(estimated_retained_profit, 2))

    print("Voucher spending: ₹", round(voucher_spend, 2))

    print("Estimated net value: ₹",
          round(estimated_net_value, 2))

    print("\nAverage random net value: ₹",
          round(random_average_net_value, 2))

    print("Advantage over random: ₹",
          round(summary["Advantage Over Random (₹)"], 2))

    print("\nHistorical evaluation files saved.")

    return summary_df


def run_retention_analysis(churn_data, model_results):
    """
    Run the complete Phase 5 retention analysis.
    """

    retention_df = prepare_retention_decision_dataset()

    eligible_df, selection_df = select_voucher_customers(
        retention_df
    )

    sensitivity_df = run_sensitivity_analysis(
        retention_df,
        selection_df
    )

    historical_summary_df = evaluate_historical_retention(
        churn_data,
        model_results
    )

    print("\n" + "=" * 60)
    print("PHASE 5 RETENTION ANALYSIS COMPLETED")
    print("=" * 60)

    return {
        "retention_decisions": retention_df,
        "eligible_customers": eligible_df,
        "voucher_selection": selection_df,
        "sensitivity": sensitivity_df,
        "historical_summary": historical_summary_df
    }
