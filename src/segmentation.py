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
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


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
            sample_size=min(3000, len(clustering_scaled_df)),
            random_state=42
        )
        davies_bouldin = davies_bouldin_score(
            clustering_scaled_df,
            cluster_labels
        )
        calinski_harabasz = calinski_harabasz_score(
            clustering_scaled_df,
            cluster_labels
        )

        evaluation_results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette,
            "davies_bouldin_index": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
        })

        print(
            f"K={k}, "
            f"Inertia={inertia:.2f}, "
            f"Silhouette={silhouette:.4f}, "
            f"Davies-Bouldin={davies_bouldin:.4f}, "
            f"Calinski-Harabasz={calinski_harabasz:.2f}"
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
def map_cluster_ids_to_personas(cluster_profile):
    """
    Map arbitrary K-Means cluster IDs to behavioural persona names.

    The mapping is derived from the observed cluster means. It does not
    assume that a particular numeric cluster ID always means the same thing.
    """
    required_features = [
        "active_months",
        "avg_orders",
        "avg_order_value",
        "avg_app_sessions",
        "avg_payment_failures",
        "avg_delivery_delays",
    ]
    missing = [col for col in required_features if col not in cluster_profile.columns]
    if missing:
        raise ValueError(f"Cluster profile is missing required features: {missing}")
    if cluster_profile.index.has_duplicates or len(cluster_profile) != 5:
        raise ValueError("Persona mapping requires exactly five unique K-Means clusters.")

    # Lowest purchasing activity identifies the inactive / non-purchasing group.
    inactive_cluster = (
        cluster_profile
        .sort_values(
            ["avg_orders", "avg_order_value", "active_months"],
            ascending=True
        )
        .index[0]
    )
    remaining_ids = [cid for cid in cluster_profile.index if cid != inactive_cluster]

    # The strongest payment-failure cluster is the payment/support persona.
    payment_cluster = (
        cluster_profile.loc[remaining_ids, "avg_payment_failures"].idxmax()
    )
    remaining_ids.remove(payment_cluster)

    # The strongest delivery-delay cluster is the delivery/support persona.
    delivery_cluster = (
        cluster_profile.loc[remaining_ids, "avg_delivery_delays"].idxmax()
    )
    remaining_ids.remove(delivery_cluster)

    # Rank the two remaining clusters by activity, order value and app usage.
    engagement_features = [
        "active_months",
        "avg_orders",
        "avg_order_value",
        "avg_app_sessions",
    ]
    engagement_ranks = (
        cluster_profile.loc[remaining_ids, engagement_features]
        .rank(pct=True)
        .mean(axis=1)
    )
    low_engagement_cluster = engagement_ranks.idxmin()
    regular_cluster = next(
        cid for cid in remaining_ids if cid != low_engagement_cluster
    )

    cluster_names = {
        regular_cluster: "Regular / Engaged",
        low_engagement_cluster: "Low-Engagement",
        payment_cluster: "Payment & Support Problems",
        delivery_cluster: "Delivery & Support Problems",
        inactive_cluster: "Inactive / Non-Purchasing",
    }
    if len(set(cluster_names.values())) != 5:
        raise ValueError("Persona assignment did not produce five unique personas.")
    return cluster_names


def build_customer_personas():
    """
    Create customer personas from the current K=5 cluster profiles.

    Cluster IDs are arbitrary K-Means labels. Therefore, persona names
    are assigned from the observed behavioural profiles rather than
    assuming that a particular cluster ID always represents the same
    persona. Counts and percentages are calculated from current data.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\\n" + "=" * 60)
    print("FINAL CUSTOMER SEGMENTS AND PERSONAS")
    print("=" * 60)

    candidate_cluster_df = pd.read_csv(
        OUTPUT_DIR / "candidate_cluster_assignments.csv"
    )

    required_columns = ["customer_id", "cluster_k5"] + SEGMENTATION_FEATURES
    missing_columns = [
        column for column in required_columns
        if column not in candidate_cluster_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Candidate cluster file is missing columns: {missing_columns}"
        )

    if candidate_cluster_df["customer_id"].duplicated().any():
        raise ValueError(
            "Candidate cluster assignments contain duplicate customer IDs."
        )

    cluster_profile = (
        candidate_cluster_df
        .groupby("cluster_k5")[SEGMENTATION_FEATURES]
        .mean()
    )

    cluster_names = map_cluster_ids_to_personas(cluster_profile)


    candidate_cluster_df["customer_segment"] = (
        candidate_cluster_df["cluster_k5"].map(cluster_names)
    )

    if candidate_cluster_df["customer_segment"].isna().any():
        raise ValueError(
            "Some customers could not be assigned a persona."
        )

    # Save final customer segment assignments.
    customer_segments_final = candidate_cluster_df[
        ["customer_id", "cluster_k5", "customer_segment"]
    ].copy()

    customer_segments_final.to_csv(
        OUTPUT_DIR / "customer_segments_final.csv",
        index=False
    )

    # Calculate current counts and percentages from actual assignments.
    segment_counts = (
        candidate_cluster_df["customer_segment"]
        .value_counts()
    )

    segment_percentages = (
        candidate_cluster_df["customer_segment"]
        .value_counts(normalize=True)
        .mul(100)
    )

    segment_order = [
        "Regular / Engaged",
        "Low-Engagement",
        "Payment & Support Problems",
        "Delivery & Support Problems",
        "Inactive / Non-Purchasing"
    ]

    segment_distribution = pd.DataFrame({
        "customer_count": segment_counts.reindex(
            segment_order, fill_value=0
        ),
        "customer_percentage": segment_percentages.reindex(
            segment_order, fill_value=0
        ).round(2)
    })

    print("\\nDATA-DRIVEN CLUSTER-TO-PERSONA MAPPING")
    for cluster_id, persona in cluster_names.items():
        print(f"Cluster {cluster_id}: {persona}")

    print("\\nCUSTOMER SEGMENT DISTRIBUTION")
    print(segment_distribution)

    # Behavioural profile by the newly assigned persona.
    segment_profile = (
        candidate_cluster_df
        .groupby("customer_segment")[SEGMENTATION_FEATURES]
        .mean()
        .reindex(segment_order)
        .round(2)
    )

    segment_profile.to_csv(
        OUTPUT_DIR / "segment_profile.csv"
    )

    # Business actions are based on the behavioural persona.
    business_actions = {
        "Regular / Engaged":
            "Loyalty rewards and referral campaigns",
        "Low-Engagement":
            "Personalized offers and engagement campaigns",
        "Payment & Support Problems":
            "Improve payment reliability and customer support",
        "Delivery & Support Problems":
            "Improve delivery reliability and service recovery",
        "Inactive / Non-Purchasing":
            "Re-engagement campaigns"
    }

    customer_personas = segment_distribution.reset_index()
    customer_personas = customer_personas.rename(
        columns={"index": "customer_segment"}
    )
    customer_personas["business_action"] = (
        customer_personas["customer_segment"].map(business_actions)
    )

    # Load original churn labels and use Month 14 for segment-level
    # descriptive churn analysis.
    labels_df = pd.read_csv(
        PROJECT_ROOT / "data" / "raw" / "labels_train.csv"
    )

    snapshot_14_labels = labels_df[
        labels_df["snapshot_month"] == 14
    ].copy()

    print("\\nMonth 14 label records:", len(snapshot_14_labels))
    print(
        "Unique Month 14 customers:",
        snapshot_14_labels["customer_id"].nunique()
    )

    segment_churn_df = snapshot_14_labels.merge(
        customer_segments_final,
        on="customer_id",
        how="inner",
        validate="one_to_one"
    )

    print("Merged Month 14 records:", len(segment_churn_df))
    print(
        "Unique customers in merged data:",
        segment_churn_df["customer_id"].nunique()
    )

    segment_churn_rate = (
        segment_churn_df
        .groupby("customer_segment")["churned_next_month"]
        .mean()
        .mul(100)
        .round(2)
        .reindex(segment_order)
        .rename("churned_next_month")
        .reset_index()
    )

    segment_churn_rate.to_csv(
        OUTPUT_DIR / "segment_churn_rates.csv",
        index=False
    )

    print("\\nCHURN RATE BY CUSTOMER SEGMENT")
    print(
        segment_churn_rate.sort_values(
            "churned_next_month",
            ascending=False
        ).to_string(index=False)
    )

    customer_personas = customer_personas.merge(
        segment_churn_rate,
        on="customer_segment",
        how="left",
        validate="one_to_one"
    )

    customer_personas.to_csv(
        OUTPUT_DIR / "customer_personas.csv",
        index=False
    )

    # Combine persona information with behavioural profiles.
    customer_persona_sheet = customer_personas.merge(
        segment_profile.reset_index(),
        on="customer_segment",
        how="left",
        validate="one_to_one"
    )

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

    customer_persona_sheet = customer_persona_sheet.rename(
        columns={
            "customer_segment": "Customer Segment",
            "customer_count": "Customer Count",
            "customer_percentage": "Customer Share (%)",
            "active_months": "Active Months",
            "avg_orders": "Average Orders",
            "avg_order_value": "Average Order Value (INR)",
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

    print("\\nFINAL PERSONA REPORT")
    print(customer_persona_sheet.to_string(index=False))

    # Final integrity checks: every clustered customer must appear
    # exactly once, and persona counts must sum to the dataset size.
    if int(customer_personas["customer_count"].sum()) != len(
        customer_segments_final
    ):
        raise ValueError(
            "Persona counts do not sum to the total customer count."
        )

    if not np.isclose(
        customer_personas["customer_percentage"].sum(),
        100.0,
        atol=0.02
    ):
        raise ValueError(
            "Persona percentages do not sum to approximately 100%."
        )

    print("\\nSaved Phase 2 outputs:")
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

from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


def calculate_cluster_quality_metrics(features, labels):
    """
    Return complementary internal clustering-quality metrics.

    Silhouette: higher is better.
    Davies-Bouldin: lower is better.
    Calinski-Harabasz: higher is better.
    """
    features = np.asarray(features)
    labels = np.asarray(labels)

    if features.ndim != 2:
        raise ValueError("features must be a 2D array.")
    if len(features) != len(labels):
        raise ValueError("features and labels must have equal row counts.")
    if len(np.unique(labels)) < 2:
        raise ValueError("At least two clusters are required.")
    if len(np.unique(labels)) >= len(labels):
        raise ValueError("Number of clusters must be smaller than row count.")

    silhouette = silhouette_score(
        features,
        labels,
        sample_size=min(3000, len(features)),
        random_state=42,
    )
    return {
        "silhouette_score": float(silhouette),
        "davies_bouldin_index": float(
            davies_bouldin_score(features, labels)
        ),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(features, labels)
        ),
    }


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

    # Report cluster separation separately from seed stability.
    # These quality metrics are calculated on the seed-21 K=5 assignment.
    quality_metrics = calculate_cluster_quality_metrics(
        clustering_scaled_df,
        cluster_results[0],
    )
    quality_summary = pd.DataFrame([{
        "n_clusters": 5,
        **quality_metrics,
    }])
    quality_summary.to_csv(
        OUTPUT_DIR / "kmeans_quality_k5.csv",
        index=False,
    )

    print("\nSEED COMPARISONS")
    print(stability_summary.to_string(index=False))

    print("\nAverage seed-to-seed ARI:", round(average_ari, 4))
    print("\nK=5 cluster quality (seed 21):")
    print(quality_summary.round(4).to_string(index=False))
    print(
        "\nInterpretation: ARI measures reproducibility across seeds; "
        "it does not measure how clearly separated the clusters are."
    )

    stability_summary.to_csv(
        OUTPUT_DIR / "kmeans_stability.csv",
        index=False
    )

    print("\nSaved: outputs/kmeans_stability.csv")

    return stability_summary
