import numpy as np
import pandas as pd
import pytest

from src.segmentation import (
    calculate_cluster_quality_metrics,
    map_cluster_ids_to_personas,
)


def test_cluster_quality_metrics_return_expected_metrics():
    features = np.array([
        [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
        [5.0, 5.0], [5.0, 6.0], [6.0, 5.0], [6.0, 6.0],
    ])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    metrics = calculate_cluster_quality_metrics(features, labels)

    assert set(metrics) == {
        "silhouette_score",
        "davies_bouldin_index",
        "calinski_harabasz_score",
    }
    assert all(np.isfinite(value) for value in metrics.values())
    assert -1 <= metrics["silhouette_score"] <= 1
    assert metrics["davies_bouldin_index"] >= 0
    assert metrics["calinski_harabasz_score"] > 0


def test_cluster_quality_rejects_single_cluster():
    features = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
    labels = np.array([0, 0, 0])

    with pytest.raises(ValueError, match="At least two clusters"):
        calculate_cluster_quality_metrics(features, labels)



def test_persona_mapping_uses_behavioural_profiles_not_cluster_ids():
    # These are the K=5 profile means from the paise-corrected follow-up run.
    profiles = pd.DataFrame(
        {
            "active_months": [6.69, 9.74, 5.22, 1.48, 6.09],
            "avg_orders": [1.69, 2.99, 2.34, 0.00, 2.77],
            "avg_order_value": [1398.22, 3539.71, 3055.99, 0.00, 2989.63],
            "avg_app_sessions": [3.40, 8.79, 5.50, 1.52, 7.32],
            "avg_payment_failures": [0.04, 0.06, 0.44, 0.00, 0.04],
            "avg_delivery_delays": [0.09, 0.16, 0.17, 0.00, 0.52],
        },
        index=[0, 1, 2, 3, 4],
    )

    mapping = map_cluster_ids_to_personas(profiles)

    assert mapping == {
        0: "Low-Engagement",
        1: "Regular / Engaged",
        2: "Payment & Support Problems",
        3: "Inactive / Non-Purchasing",
        4: "Delivery & Support Problems",
    }
