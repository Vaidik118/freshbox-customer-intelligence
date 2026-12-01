import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


SEGMENTATION_FEATURES = [
    "active_months",
    "avg_orders",
    "avg_order_value",
    "avg_skipped_weeks",
    "avg_rating",
    "avg_support_tickets",
    "avg_delivery_delays",
    "avg_payment_failures",
    "avg_app_sessions"
]


def prepare_segmentation_data():
    """
    Reproduce original FreshBox Phase 2 preprocessing.

    Steps:
    1. Aggregate monthly customer behaviour.
    2. Merge customer profiles.
    3. Create missing-value indicators.
    4. Impute missing values.
    5. Apply log transformation.
    6. Scale features using RobustScaler.
    """

    print("=" * 60)
    print("FRESHBOX CUSTOMER SEGMENTATION PREPROCESSING")
    print("=" * 60)

    # Load Phase 1 cleaned datasets
    customers_clean_df = pd.read_csv(
        PROCESSED_DATA_DIR / "customers_cleaned.csv"
    )

    monthly_clean_df = pd.read_csv(
        PROCESSED_DATA_DIR / "monthly_activity_cleaned.csv"
    )

    print("\nCustomers dataset:", customers_clean_df.shape)
    print("Monthly activity dataset:", monthly_clean_df.shape)

    # Step 1: Customer-level feature aggregation
    monthly_customer_features = (
        monthly_clean_df.groupby("customer_id").agg(
            active_months=("month", "nunique"),
            avg_orders=("orders", "mean"),
            avg_order_value=("order_value_inr", "mean"),
            avg_skipped_weeks=("skipped_weeks", "mean"),
            avg_rating=("avg_rating", "mean"),
            avg_support_tickets=("support_tickets", "mean"),
            avg_delivery_delays=(
                "delivery_delays",
                lambda x: x[x >= 0].mean()
            ),
            avg_payment_failures=("payment_failures", "mean"),
            avg_app_sessions=("app_sessions", "mean")
        ).reset_index()
    )

    print("\nAggregated customer features:")
    print(monthly_customer_features.shape)

    # Step 2: Merge customer profiles
    customer_segmentation_df = customers_clean_df.merge(
        monthly_customer_features,
        on="customer_id",
        how="inner"
    )

    print("\nMerged segmentation dataset:")
    print(customer_segmentation_df.shape)

    # Step 3: Create missing-value indicators
    customer_segmentation_df["rating_missing"] = (
        customer_segmentation_df["avg_rating"].isna().astype(int)
    )

    customer_segmentation_df["delivery_delay_missing"] = (
        customer_segmentation_df["avg_delivery_delays"]
        .isna()
        .astype(int)
    )

    print("\nMissing-value indicators:")
    print(
        customer_segmentation_df[
            ["rating_missing", "delivery_delay_missing"]
        ].sum()
    )

    # Step 4: Median imputation
    rating_median = customer_segmentation_df["avg_rating"].median()

    delivery_median = (
        customer_segmentation_df["avg_delivery_delays"].median()
    )

    customer_segmentation_df["avg_rating"] = (
        customer_segmentation_df["avg_rating"].fillna(rating_median)
    )

    customer_segmentation_df["avg_delivery_delays"] = (
        customer_segmentation_df["avg_delivery_delays"]
        .fillna(delivery_median)
    )

    print("\nImputation values:")
    print("Average rating median:", rating_median)
    print("Average delivery delays median:", delivery_median)

    # Step 5: Select segmentation features
    clustering_input_df = (
        customer_segmentation_df[SEGMENTATION_FEATURES].copy()
    )

    # Log transformation of average order value
    clustering_input_df["avg_order_value"] = np.log1p(
        clustering_input_df["avg_order_value"]
    )

    print("\nMissing values before scaling:")
    print(clustering_input_df.isnull().sum())

    # Step 6: Robust scaling
    scaler = RobustScaler()

    scaled_data = scaler.fit_transform(clustering_input_df)

    clustering_scaled_df = pd.DataFrame(
        scaled_data,
        columns=clustering_input_df.columns,
        index=clustering_input_df.index
    )

    print("\nScaled dataset shape:")
    print(clustering_scaled_df.shape)

    print("\nScaled dataset missing values:")
    print(clustering_scaled_df.isnull().sum().sum())

    print("\nSegmentation preprocessing completed.")

    return (
        customer_segmentation_df,
        clustering_input_df,
        clustering_scaled_df,
        scaler
    )

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def run_kmeans_experiments():
    """
    Reproduce original FreshBox K-Means experiments.

    Tests K=2 to K=10 and compares K=3 with K=5.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        customer_segmentation_df,
        clustering_input_df,
        clustering_scaled_df,
        scaler
    ) = prepare_segmentation_data()

    print("\n" + "=" * 60)
    print("K-MEANS CLUSTER EXPERIMENTS")
    print("=" * 60)

    # Step 1: Test K values from 2 to 10
    evaluation_results = []

    for k in range(2, 11):

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        cluster_labels = kmeans.fit_predict(clustering_scaled_df)

        inertia = kmeans.inertia_

        silhouette = silhouette_score(
            clustering_scaled_df,
            cluster_labels,
            sample_size=3000,
            random_state=42
        )

        evaluation_results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

        print(
            f"K={k}, "
            f"Inertia={inertia:.2f}, "
            f"Silhouette Score={silhouette:.4f}"
        )

    evaluation_df = pd.DataFrame(evaluation_results)

    evaluation_df.to_csv(
        OUTPUT_DIR / "kmeans_evaluation.csv",
        index=False
    )

    # Step 2: Compare K=3 and K=5
    candidate_cluster_df = customer_segmentation_df.copy()

    for k in [3, 5]:

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        candidate_cluster_df[f"cluster_k{k}"] = (
            kmeans.fit_predict(clustering_scaled_df)
        )

    # Step 3: Generate cluster profiles
    cluster_k3_profile = (
        candidate_cluster_df
        .groupby("cluster_k3")[SEGMENTATION_FEATURES]
        .mean()
    )

    cluster_k5_profile = (
        candidate_cluster_df
        .groupby("cluster_k5")[SEGMENTATION_FEATURES]
        .mean()
    )

    cluster_k3_profile.to_csv(
        OUTPUT_DIR / "cluster_k3_profile.csv"
    )

    cluster_k5_profile.to_csv(
        OUTPUT_DIR / "cluster_k5_profile.csv"
    )

    # Step 4: Compare cluster sizes
    cluster_size_comparison = pd.DataFrame({
        "K=3 Count": (
            candidate_cluster_df["cluster_k3"]
            .value_counts()
            .sort_index()
        ),
        "K=5 Count": (
            candidate_cluster_df["cluster_k5"]
            .value_counts()
            .sort_index()
        )
    })

    cluster_size_comparison.to_csv(
        OUTPUT_DIR / "cluster_size_comparison.csv"
    )

    # Step 5: Export candidate cluster assignments
    candidate_cluster_df.to_csv(
        OUTPUT_DIR / "candidate_cluster_assignments.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("CLUSTER SIZE COMPARISON")
    print("=" * 60)

    print(cluster_size_comparison)

    print("\n" + "=" * 60)
    print("K=3 CLUSTER PROFILE")
    print("=" * 60)

    print(cluster_k3_profile.round(2))

    print("\n" + "=" * 60)
    print("K=5 CLUSTER PROFILE")
    print("=" * 60)

    print(cluster_k5_profile.round(2))

    print("\nK-Means experiments completed.")

    return (
        evaluation_df,
        candidate_cluster_df,
        cluster_k3_profile,
        cluster_k5_profile
    )
def build_customer_personas():
    """
    Create final customer segments and business personas
    using the original FreshBox Phase 2 methodology.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("FINAL CUSTOMER SEGMENTS AND PERSONAS")
    print("=" * 60)

    # Load candidate assignments generated by K-Means experiments
    candidate_cluster_df = pd.read_csv(
        OUTPUT_DIR / "candidate_cluster_assignments.csv"
    )

    # Original cluster names
    cluster_names = {
        0: "Inactive / Non-Purchasing",
        1: "Low-Engagement",
        2: "Regular / Engaged",
        3: "Service and Payment Problems",
        4: "High-Value"
    }

    candidate_cluster_df["customer_segment"] = (
        candidate_cluster_df["cluster_k5"].map(cluster_names)
    )

    # Final customer segment assignments
    customer_segments_final = candidate_cluster_df[
        ["customer_id", "cluster_k5", "customer_segment"]
    ].copy()

    customer_segments_final.to_csv(
        OUTPUT_DIR / "customer_segments_final.csv",
        index=False
    )

    # Segment distribution
    segment_counts = (
        candidate_cluster_df["customer_segment"]
        .value_counts()
    )

    segment_percentages = (
        candidate_cluster_df["customer_segment"]
        .value_counts(normalize=True)
        .mul(100)
    )

    print("\nCUSTOMER SEGMENT DISTRIBUTION")

    print(
        pd.DataFrame({
            "customer_count": segment_counts,
            "customer_percentage": segment_percentages.round(2)
        })
    )

    # Behavioural profile
    segment_profile = (
        candidate_cluster_df
        .groupby("customer_segment")[SEGMENTATION_FEATURES]
        .mean()
        .round(2)
    )

    segment_profile.to_csv(
        OUTPUT_DIR / "segment_profile.csv"
    )

    # Original business personas
    customer_personas = pd.DataFrame({
        "customer_segment": [
            "Regular / Engaged",
            "Low-Engagement",
            "Service and Payment Problems",
            "High-Value",
            "Inactive / Non-Purchasing"
        ],
        "customer_count": [10416, 6103, 2025, 1073, 231],
        "customer_percentage": [52.48, 30.75, 10.20, 5.41, 1.16],
        "business_action": [
            "Loyalty rewards and referral campaigns",
            "Personalized offers and engagement campaigns",
            "Improve payment reliability and customer support",
            "Premium offers and customer retention",
            "Re-engagement campaigns"
        ]
    })

    # Verify persona counts against actual clustering results
    actual_counts = segment_counts.to_dict()

    for _, row in customer_personas.iterrows():

        actual_count = actual_counts.get(
            row["customer_segment"], 0
        )

        if actual_count != row["customer_count"]:
            raise ValueError(
                f"Count mismatch for {row['customer_segment']}: "
                f"expected {row['customer_count']}, "
                f"found {actual_count}"
            )

    # Load original churn labels
    labels_df = pd.read_csv(
        PROJECT_ROOT / "data" / "raw" / "labels_train.csv"
    )

    # Select Month 14 labels
    snapshot_14_labels = labels_df[
        labels_df["snapshot_month"] == 14
    ].copy()

    print("\nMonth 14 label records:", len(snapshot_14_labels))
    print(
        "Unique Month 14 customers:",
        snapshot_14_labels["customer_id"].nunique()
    )

    # Merge Month 14 labels with final customer segments
    segment_churn_df = snapshot_14_labels.merge(
        customer_segments_final,
        on="customer_id",
        how="inner"
    )

    print("Merged Month 14 records:", len(segment_churn_df))
    print(
        "Unique customers in merged data:",
        segment_churn_df["customer_id"].nunique()
    )

    # Calculate churn rate by segment
    segment_churn_rate = (
        segment_churn_df
        .groupby("customer_segment")["churned_next_month"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
    )

    segment_churn_rate.to_csv(
        OUTPUT_DIR / "segment_churn_rates.csv",
        index=False
    )

    print("\nCHURN RATE BY CUSTOMER SEGMENT")
    print(
        segment_churn_rate.sort_values(
            "churned_next_month",
            ascending=False
        ).to_string(index=False)
    )

    # Add churn rate to persona information
    customer_personas = customer_personas.merge(
        segment_churn_rate,
        on="customer_segment",
        how="left"
    )

    customer_personas.to_csv(
        OUTPUT_DIR / "customer_personas.csv",
        index=False
    )

    # Combine persona information with behavioural profiles
    segment_profile_reset = segment_profile.reset_index()

    customer_persona_sheet = customer_personas.merge(
        segment_profile_reset,
        on="customer_segment",
        how="left"
    )

    # Preserve original notebook column arrangement
    customer_persona_sheet = customer_persona_sheet[
        [
            "customer_segment",
            "customer_count",
            "customer_percentage",
            "active_months",
            "avg_orders",
            "avg_order_value",
            "avg_skipped_weeks",
            "avg_rating",
            "avg_support_tickets",
            "avg_delivery_delays",
            "avg_payment_failures",
            "avg_app_sessions",
            "churned_next_month",
            "business_action"
        ]
    ]

    # Business-friendly column names
    customer_persona_sheet = customer_persona_sheet.rename(
        columns={
            "customer_segment": "Customer Segment",
            "customer_count": "Customer Count",
            "customer_percentage": "Customer Share (%)",
            "active_months": "Active Months",
            "avg_orders": "Average Orders",
            "avg_order_value": "Median/Mean Order Value (INR)",
            "avg_skipped_weeks": "Skipped Weeks",
            "avg_rating": "Average Rating",
            "avg_support_tickets": "Support Tickets",
            "avg_delivery_delays": "Delivery Delays",
            "avg_payment_failures": "Payment Failures",
            "avg_app_sessions": "App Sessions",
            "churned_next_month": "Churn Rate (%)",
            "business_action": "Recommended Business Action"
        }
    )

    customer_persona_sheet = customer_persona_sheet.round(2)

    customer_persona_sheet.to_csv(
        OUTPUT_DIR / "customer_persona_sheet.csv",
        index=False
    )

    print("\nFINAL PERSONA REPORT")
    print(customer_persona_sheet.to_string(index=False))

    print("\nSaved Phase 2 outputs:")
    print("- customer_segments_final.csv")
    print("- customer_personas.csv")
    print("- customer_persona_sheet.csv")
    print("- segment_profile.csv")
    print("- segment_churn_rates.csv")

    return (
        customer_segments_final,
        customer_personas,
        customer_persona_sheet
    )
from sklearn.metrics import adjusted_rand_score


def check_clustering_stability():
    """
    Reproduce the original K-Means seed stability analysis.
    """

    (
        customer_segmentation_df,
        clustering_input_df,
        clustering_scaled_df,
        scaler
    ) = prepare_segmentation_data()

    print("\n" + "=" * 60)
    print("K-MEANS CLUSTERING STABILITY")
    print("=" * 60)

    seeds = [21, 42, 100, 123, 2026]

    cluster_results = []

    for seed in seeds:

        model = KMeans(
            n_clusters=5,
            random_state=seed,
            n_init=10
        )

        labels = model.fit_predict(clustering_scaled_df)

        cluster_results.append(labels)

    stability_results = []

    for i in range(1, len(seeds)):

        ari = adjusted_rand_score(
            cluster_results[0],
            cluster_results[i]
        )

        stability_results.append({
            "seed_comparison": f"{seeds[0]} vs {seeds[i]}",
            "adjusted_rand_index": ari
        })

    stability_summary = pd.DataFrame(stability_results)

    average_ari = stability_summary[
        "adjusted_rand_index"
    ].mean()

    print("\nSEED COMPARISONS")
    print(stability_summary.to_string(index=False))

    print("\nAverage ARI:", round(average_ari, 4))

    stability_summary.to_csv(
        OUTPUT_DIR / "kmeans_stability.csv",
        index=False
    )

    print("\nSaved: outputs/kmeans_stability.csv")

    return stability_summary
