import numpy as np
import pytest

from src.segmentation import calculate_cluster_quality_metrics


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
