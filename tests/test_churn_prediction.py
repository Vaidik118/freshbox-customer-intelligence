import numpy as np
import pytest

from src.churn_prediction import select_churn_threshold_by_f1


def test_threshold_selection_uses_supplied_validation_probabilities():
    y_true = np.array([0, 1, 1, 0])
    probabilities = np.array([0.10, 0.80, 0.70, 0.20])

    threshold = select_churn_threshold_by_f1(
        y_true, probabilities, thresholds=[0.3, 0.5, 0.75]
    )

    assert threshold == 0.5


def test_threshold_selection_rejects_out_of_range_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        select_churn_threshold_by_f1(
            [0, 1], [0.2, 1.2], thresholds=[0.5]
        )


def test_threshold_selection_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal non-zero length"):
        select_churn_threshold_by_f1([0, 1], [0.2], thresholds=[0.5])
