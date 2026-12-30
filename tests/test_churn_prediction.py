import numpy as np
import pytest

from src.churn_prediction import select_churn_threshold_by_f1


def test_threshold_selection_prefers_higher_threshold_when_f1_ties():
    y_true = np.array([0, 1, 1, 0])
    probabilities = np.array([0.10, 0.80, 0.70, 0.20])

    threshold = select_churn_threshold_by_f1(
        y_true, probabilities, thresholds=[0.3, 0.5, 0.75]
    )

    # Thresholds 0.3 and 0.5 both achieve the best F1 score.
    # The implementation deliberately chooses the higher threshold
    # as the more conservative operating point.
    assert threshold == 0.5


def test_threshold_selection_rejects_out_of_range_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        select_churn_threshold_by_f1(
            [0, 1], [0.2, 1.2], thresholds=[0.5]
        )


def test_threshold_selection_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal non-zero length"):
        select_churn_threshold_by_f1([0, 1], [0.2], thresholds=[0.5])


def test_sigmoid_calibrator_returns_valid_probabilities():
    from sklearn.linear_model import LogisticRegression
    from src.churn_prediction import fit_sigmoid_calibrator

    rng = np.random.RandomState(7)
    X_train = rng.normal(size=(100, 3))
    y_train = (X_train[:, 0] + 0.2 * rng.normal(size=100) > 0).astype(int)
    X_cal = rng.normal(size=(60, 3))
    y_cal = (X_cal[:, 0] + 0.2 * rng.normal(size=60) > 0).astype(int)

    base_model = LogisticRegression(max_iter=500).fit(X_train, y_train)
    calibrated = fit_sigmoid_calibrator(base_model, X_cal, y_cal)
    probabilities = calibrated.predict_proba(X_cal)[:, 1]

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_sigmoid_calibrator_rejects_one_class_calibration_data():
    from sklearn.linear_model import LogisticRegression
    from src.churn_prediction import fit_sigmoid_calibrator

    rng = np.random.RandomState(11)
    X_train = rng.normal(size=(40, 2))
    y_train = (X_train[:, 0] > 0).astype(int)
    base_model = LogisticRegression().fit(X_train, y_train)

    with pytest.raises(ValueError, match="both classes"):
        fit_sigmoid_calibrator(
            base_model,
            rng.normal(size=(10, 2)),
            np.zeros(10, dtype=int),
        )
