import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_COLUMNS = [
    "orders",
    "order_value_inr",
    "discount_used_inr",
    "skipped_weeks",
    "avg_rating",
    "support_tickets",
    "delivery_delays",
    "payment_failures",
    "app_sessions",
    "avg_rating_missing_flag"
]


def prepare_churn_data():
    """
    Prepare the historical churn modelling dataset.

    Preserve the original notebook methodology:
    - Inner join labels with cleaned monthly activity.
    - Use the original 10 churn features.
    - Split by snapshot month.
    - Impute avg_rating using the training median.
    - Encode the missing-rating flag.
    """

    print("=" * 60)
    print("PHASE 3: CHURN DATA PREPARATION")
    print("=" * 60)

    # Load datasets
    labels_df = pd.read_csv(
        RAW_DATA_DIR / "labels_train.csv"
    )

    monthly_df = pd.read_csv(
        PROCESSED_DATA_DIR / "monthly_activity_cleaned.csv"
    )

    # Join labels with monthly customer activity
    churn_data_df = labels_df.merge(
        monthly_df,
        left_on=["customer_id", "snapshot_month"],
        right_on=["customer_id", "month"],
        how="inner"
    )

    print("\nMerged dataset shape:", churn_data_df.shape)

    # Define target and features
    target = churn_data_df["churned_next_month"].copy()

    X = churn_data_df[FEATURE_COLUMNS].copy()

    print("Feature dataset shape:", X.shape)
    print("Target shape:", target.shape)

    # Time-based split
    train_mask = churn_data_df["snapshot_month"] <= 11

    val_mask = churn_data_df["snapshot_month"].isin([12, 13])

    test_mask = churn_data_df["snapshot_month"] == 14

    X_train = X.loc[train_mask].copy()
    y_train = target.loc[train_mask].copy()

    X_val = X.loc[val_mask].copy()
    y_val = target.loc[val_mask].copy()

    X_test = X.loc[test_mask].copy()
    y_test = target.loc[test_mask].copy()

    print("\nTIME-BASED DATA SPLIT")
    print("-" * 40)

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Testing:", X_test.shape, y_test.shape)

    # Impute missing ratings using training median only
    rating_median = X_train["avg_rating"].median()

    X_train["avg_rating"] = (
        X_train["avg_rating"].fillna(rating_median)
    )

    X_val["avg_rating"] = (
        X_val["avg_rating"].fillna(rating_median)
    )

    X_test["avg_rating"] = (
        X_test["avg_rating"].fillna(rating_median)
    )

    # Encode missing-rating indicator
    for dataframe in [X_train, X_val, X_test]:

        dataframe["avg_rating_missing_flag"] = (
            dataframe["avg_rating_missing_flag"]
            .map({
                "No": 0,
                "Yes": 1
            })
        )

    print("\nPREPROCESSING")
    print("-" * 40)

    print("Training rating median:", rating_median)

    print(
        "Training missing values:",
        X_train.isnull().sum().sum()
    )

    print(
        "Validation missing values:",
        X_val.isnull().sum().sum()
    )

    print(
        "Testing missing values:",
        X_test.isnull().sum().sum()
    )

    print("\nTARGET DISTRIBUTION")

    for name, y in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(f"\n{name}:")
        print(
            y.value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

    # Save the merged modelling dataset for reproducibility
    churn_data_df.to_csv(
        PROCESSED_DATA_DIR / "churn_modeling_dataset.csv",
        index=False
    )

    print("\nSaved merged dataset:")
    print(
        PROCESSED_DATA_DIR / "churn_modeling_dataset.csv"
    )

    # Validate expected dataset sizes
    assert len(X_train) == 91190
    assert len(X_val) == 18531
    assert len(X_test) == 8949

    assert X_train.isnull().sum().sum() == 0
    assert X_val.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0

    assert X_train.shape[1] == 10
    assert X_val.shape[1] == 10
    assert X_test.shape[1] == 10

    print("\nCHURN DATA PREPARATION VALIDATION PASSED")

    return {
        "churn_data_df": churn_data_df,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "rating_median": rating_median,
        "feature_columns": FEATURE_COLUMNS
    }
def train_and_evaluate_models(churn_data):
    """
    Train and compare churn models, calibrate the selected
    HistGradientBoosting model on Month 12, select its operating
    threshold on Month 13, and evaluate once on untouched Month 14.

    Month 14 remains the final out-of-time evaluation period.
    """

    import joblib
    import numpy as np

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import (
        RandomForestClassifier,
        HistGradientBoostingClassifier
    )
    from sklearn.frozen import FrozenEstimator
    from sklearn.calibration import (
        CalibratedClassifierCV,
        calibration_curve
    )

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix,
        brier_score_loss
    )

    from sklearn.inspection import permutation_importance

    print("\n" + "=" * 60)
    print("PHASE 3: CHURN MODEL TRAINING AND CALIBRATION")
    print("=" * 60)

    X_train = churn_data["X_train"]
    y_train = churn_data["y_train"]
    X_val = churn_data["X_val"]
    y_val = churn_data["y_val"]
    X_test = churn_data["X_test"]
    y_test = churn_data["y_test"]
    churn_data_df = churn_data["churn_data_df"]

    # Keep the original candidate models and validation comparison.
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            ))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42
        )
    }

    original_thresholds = {
        "Logistic Regression": 0.65,
        "Random Forest": 0.30,
        "Gradient Boosting": 0.15
    }

    validation_results = []
    test_results = []
    validation_probabilities = {}
    test_probabilities = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        validation_probabilities[name] = val_prob

        threshold = original_thresholds[name]
        val_pred = (val_prob >= threshold).astype(int)

        validation_results.append({
            "Model": name,
            "Threshold": threshold,
            "ROC_AUC": roc_auc_score(y_val, val_prob),
            "PR_AUC": average_precision_score(y_val, val_prob),
            "Precision": precision_score(y_val, val_pred, zero_division=0),
            "Recall": recall_score(y_val, val_pred, zero_division=0),
            "F1_Score": f1_score(y_val, val_pred, zero_division=0),
            "Accuracy": accuracy_score(y_val, val_pred)
        })

        test_prob = model.predict_proba(X_test)[:, 1]
        test_probabilities[name] = test_prob
        test_pred = (test_prob >= threshold).astype(int)

        test_results.append({
            "Model": name,
            "Threshold": threshold,
            "ROC_AUC": roc_auc_score(y_test, test_prob),
            "PR_AUC": average_precision_score(y_test, test_prob),
            "Precision": precision_score(y_test, test_pred, zero_division=0),
            "Recall": recall_score(y_test, test_pred, zero_division=0),
            "F1_Score": f1_score(y_test, test_pred, zero_division=0),
            "Accuracy": accuracy_score(y_test, test_pred)
        })

        print(
            f"{name} validation PR-AUC:",
            round(average_precision_score(y_val, val_prob), 4)
        )

    validation_df = pd.DataFrame(validation_results).sort_values(
        "PR_AUC", ascending=False
    )
    test_df = pd.DataFrame(test_results).sort_values(
        "PR_AUC", ascending=False
    )

    validation_df.to_csv(
        OUTPUT_DIR / "churn_validation_comparison.csv",
        index=False
    )
    test_df.to_csv(
        OUTPUT_DIR / "churn_test_comparison.csv",
        index=False
    )

    print("\nVALIDATION MODEL COMPARISON")
    print(validation_df.round(4).to_string(index=False))
    print("\nMONTH 14 RAW MODEL COMPARISON")
    print(test_df.round(4).to_string(index=False))

    # ---------------------------------------------------------
    # TEMPORAL PROBABILITY CALIBRATION
    # ---------------------------------------------------------
    # Base model is trained on months <= 11.
    # Fit sigmoid calibration on Month 12 only.
    # Select the operating threshold on Month 13 only.
    # Report final calibrated metrics on untouched Month 14.
    # ---------------------------------------------------------

    validation_months = churn_data_df.loc[
        X_val.index, "snapshot_month"
    ].astype(int)

    calibration_mask = validation_months.eq(12)
    threshold_mask = validation_months.eq(13)

    if calibration_mask.sum() == 0 or threshold_mask.sum() == 0:
        raise ValueError(
            "Month 12 calibration or Month 13 threshold-selection "
            "records are missing."
        )

    X_calibration = X_val.loc[calibration_mask]
    y_calibration = y_val.loc[calibration_mask]

    X_threshold = X_val.loc[threshold_mask]
    y_threshold = y_val.loc[threshold_mask]

    if y_calibration.nunique() < 2:
        raise ValueError(
            "Month 12 calibration data must contain both churn classes."
        )
    if y_threshold.nunique() < 2:
        raise ValueError(
            "Month 13 threshold data must contain both churn classes."
        )

    base_gb_model = models["Gradient Boosting"]

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_gb_model),
        method="sigmoid"
    )
    calibrated_model.fit(X_calibration, y_calibration)

    positive_class_index = list(calibrated_model.classes_).index(1)

    threshold_probabilities = calibrated_model.predict_proba(
        X_threshold
    )[:, positive_class_index]

    # Maximize F1 using Month 13 only; Month 14 is not consulted.
    threshold_candidates = np.linspace(0.05, 0.80, 76)
    threshold_scores = []

    for candidate_threshold in threshold_candidates:
        candidate_predictions = (
            threshold_probabilities >= candidate_threshold
        ).astype(int)

        threshold_scores.append(
            f1_score(
                y_threshold,
                candidate_predictions,
                zero_division=0
            )
        )

    best_position = int(np.argmax(threshold_scores))
    selected_threshold = float(threshold_candidates[best_position])

    # Evaluate raw and calibrated probabilities on Month 14.
    raw_test_probabilities = base_gb_model.predict_proba(X_test)[
        :, list(base_gb_model.classes_).index(1)
    ]
    calibrated_test_probabilities = calibrated_model.predict_proba(
        X_test
    )[:, positive_class_index]

    calibrated_test_predictions = (
        calibrated_test_probabilities >= selected_threshold
    ).astype(int)

    raw_brier = brier_score_loss(y_test, raw_test_probabilities)
    calibrated_brier = brier_score_loss(
        y_test, calibrated_test_probabilities
    )

    calibration_metrics = {
        "Calibration Method": "Sigmoid (Platt scaling)",
        "Base Model": "HistGradientBoostingClassifier",
        "Calibration Snapshot Month": 12,
        "Threshold Selection Snapshot Month": 13,
        "Evaluation Snapshot Month": 14,
        "Selected Threshold": selected_threshold,
        "Raw Brier Score": raw_brier,
        "Calibrated Brier Score": calibrated_brier,
        "Raw ROC-AUC": roc_auc_score(y_test, raw_test_probabilities),
        "Calibrated ROC-AUC": roc_auc_score(
            y_test, calibrated_test_probabilities
        ),
        "Raw PR-AUC": average_precision_score(
            y_test, raw_test_probabilities
        ),
        "Calibrated PR-AUC": average_precision_score(
            y_test, calibrated_test_probabilities
        ),
        "Calibrated Precision": precision_score(
            y_test, calibrated_test_predictions, zero_division=0
        ),
        "Calibrated Recall": recall_score(
            y_test, calibrated_test_predictions, zero_division=0
        ),
        "Calibrated F1": f1_score(
            y_test, calibrated_test_predictions, zero_division=0
        ),
        "Calibrated Accuracy": accuracy_score(
            y_test, calibrated_test_predictions
        )
    }

    pd.DataFrame([calibration_metrics]).to_csv(
        OUTPUT_DIR / "churn_calibration_metrics.csv",
        index=False
    )

    # Reliability-bin output makes calibration inspectable.
    raw_fraction, raw_mean = calibration_curve(
        y_test, raw_test_probabilities, n_bins=10, strategy="quantile"
    )
    calibrated_fraction, calibrated_mean = calibration_curve(
        y_test, calibrated_test_probabilities,
        n_bins=10, strategy="quantile"
    )

    calibration_bins_df = pd.DataFrame({
        "raw_mean_predicted_probability": raw_mean,
        "raw_fraction_positive": raw_fraction,
        "calibrated_mean_predicted_probability": calibrated_mean,
        "calibrated_fraction_positive": calibrated_fraction
    })

    calibration_bins_df.to_csv(
        OUTPUT_DIR / "churn_calibration_bins.csv",
        index=False
    )

    print("\nTEMPORAL CALIBRATION RESULTS")
    print(pd.DataFrame([calibration_metrics]).round(4).to_string(index=False))
    print(
        "\nBrier Score interpretation: lower is better. "
        "Calibration is assessed on Month 14, which was not used "
        "to fit the Month 12 calibrator or select the threshold."
    )

    # Confusion matrix and error analysis use the calibrated threshold.
    matrix = confusion_matrix(y_test, calibrated_test_predictions)

    pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ).to_csv(
        OUTPUT_DIR / "churn_confusion_matrix.csv"
    )

    # Permutation feature importance remains based on the base
    # model and Month 13 validation observations.
    print("\nCalculating permutation feature importance...")
    importance = permutation_importance(
        base_gb_model,
        X_threshold,
        y_threshold,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_threshold.columns,
        "Importance": importance.importances_mean
    }).sort_values("Importance", ascending=False)

    importance_df.to_csv(
        OUTPUT_DIR / "churn_feature_importance.csv",
        index=False
    )

    error_df = X_test.copy()
    error_df["actual_churn"] = y_test.values
    error_df["predicted_churn"] = calibrated_test_predictions
    error_df["churn_probability_raw"] = raw_test_probabilities
    error_df["churn_probability"] = calibrated_test_probabilities
    error_df["prediction_result"] = "Correct"

    error_df.loc[
        (error_df["actual_churn"] == 0)
        & (error_df["predicted_churn"] == 1),
        "prediction_result"
    ] = "False Positive"

    error_df.loc[
        (error_df["actual_churn"] == 1)
        & (error_df["predicted_churn"] == 0),
        "prediction_result"
    ] = "False Negative"

    error_df.to_csv(
        OUTPUT_DIR / "churn_error_analysis.csv",
        index=False
    )

    print("\nCALIBRATED MONTH 14 ERROR ANALYSIS")
    print(error_df["prediction_result"].value_counts().to_string())

    return {
        "models": models,
        "validation_results": validation_df,
        "test_results": test_df,
        "feature_importance": importance_df,
        "gb_model": base_gb_model,
        "calibrated_model": calibrated_model,
        "selected_threshold": selected_threshold,
        "gb_threshold": selected_threshold,
        "calibration_metrics": calibration_metrics,
    }


def generate_month15_predictions(churn_data, model_results):
    """
    Train a Month 15 deployment model without using Month 14
    to fit the base learner. Fit sigmoid calibration on Month 14
    labels and apply the calibrated model to Month 15 customers.
    """

    import joblib
    import numpy as np

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.frozen import FrozenEstimator
    from sklearn.calibration import CalibratedClassifierCV

    print("\n" + "=" * 60)
    print("PHASE 3: MONTH 15 CALIBRATED CHURN PREDICTIONS")
    print("=" * 60)

    churn_data_df = churn_data["churn_data_df"].copy()

    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test_features_cleaned.csv"
    )

    # For deployment: train the base estimator on snapshots 3-13
    # and reserve the most recent labelled snapshot (Month 14)
    # exclusively for calibrating its probabilities.
    base_train_mask = churn_data_df["snapshot_month"] < 14
    calibration_mask = churn_data_df["snapshot_month"] == 14

    X_base = churn_data_df.loc[
        base_train_mask, FEATURE_COLUMNS
    ].copy()
    y_base = churn_data_df.loc[
        base_train_mask, "churned_next_month"
    ].copy()

    X_cal = churn_data_df.loc[
        calibration_mask, FEATURE_COLUMNS
    ].copy()
    y_cal = churn_data_df.loc[
        calibration_mask, "churned_next_month"
    ].copy()

    rating_median = X_base["avg_rating"].median()

    for dataframe in (X_base, X_cal):
        dataframe["avg_rating"] = dataframe["avg_rating"].fillna(
            rating_median
        )
        dataframe["avg_rating_missing_flag"] = (
            dataframe["avg_rating_missing_flag"]
            .map({"No": 0, "Yes": 1})
        )

    X_month15 = test_df[FEATURE_COLUMNS].copy()
    X_month15["avg_rating"] = X_month15["avg_rating"].fillna(
        rating_median
    )
    X_month15["avg_rating_missing_flag"] = (
        X_month15["avg_rating_missing_flag"]
        .map({"No": 0, "Yes": 1})
    )

    if X_base.isnull().any().any() or X_cal.isnull().any().any():
        raise ValueError("Missing values remain in final churn training data.")
    if X_month15.isnull().any().any():
        raise ValueError("Missing values remain in Month 15 features.")
    if y_cal.nunique() < 2:
        raise ValueError("Month 14 must contain both classes for calibration.")

    final_base_model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    print("Base training period: snapshots 3-13")
    print("Base training shape:", X_base.shape)
    print("Calibration period: snapshot month 14")
    print("Calibration shape:", X_cal.shape)
    print("Month 15 scoring shape:", X_month15.shape)

    final_base_model.fit(X_base, y_base)

    final_calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(final_base_model),
        method="sigmoid"
    )
    final_calibrated_model.fit(X_cal, y_cal)

    positive_class_index = list(
        final_calibrated_model.classes_
    ).index(1)

    churn_probabilities = final_calibrated_model.predict_proba(
        X_month15
    )[:, positive_class_index]

    selected_threshold = float(
        model_results["selected_threshold"]
    )

    predictions_df = pd.DataFrame({
        "customer_id": test_df["customer_id"].values,
        "churn_probability": churn_probabilities
    })

    predictions_df["predicted_churn"] = (
        predictions_df["churn_probability"] >= selected_threshold
    ).astype(int)

    predictions_df["risk_status"] = np.where(
        predictions_df["predicted_churn"] == 1,
        "At Risk",
        "Not At Risk"
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "month15_churn_predictions.csv",
        index=False
    )

    model_bundle = {
        "model": final_calibrated_model,
        "base_model": final_base_model,
        "calibration_method": "sigmoid",
        "feature_columns": FEATURE_COLUMNS,
        "threshold": selected_threshold,
        "rating_median": float(rating_median),
        "model_name": "Calibrated HistGradientBoostingClassifier",
        "base_training_max_snapshot_month": 13,
        "calibration_snapshot_month": 14,
    }

    joblib.dump(
        model_bundle,
        PROJECT_ROOT / "models" / "final_churn_model.joblib"
    )

    print("\nMONTH 15 CALIBRATED RISK DISTRIBUTION")
    print(predictions_df["risk_status"].value_counts())
    print(
        "\nAverage calibrated churn probability:",
        round(float(predictions_df["churn_probability"].mean()), 6)
    )
    print("Selected threshold:", round(selected_threshold, 4))

    if len(predictions_df) != len(test_df):
        raise ValueError("Not every Month 15 customer received a prediction.")
    if not predictions_df["customer_id"].is_unique:
        raise ValueError("Duplicate customer IDs in Month 15 predictions.")
    if not predictions_df["churn_probability"].between(0, 1).all():
        raise ValueError("Invalid calibrated churn probabilities detected.")
    if predictions_df["risk_status"].isna().any():
        raise ValueError("Missing risk status in Month 15 predictions.")

    print("\nMONTH 15 CALIBRATED PREDICTION VALIDATION PASSED")
    return predictions_df

def generate_month15_predictions(churn_data):
    """
    Train the final churn model on all historical
    labelled records and predict Month 15 customers.
    """

    import joblib
    import numpy as np

    from sklearn.ensemble import HistGradientBoostingClassifier

    print("\n" + "=" * 60)
    print("PHASE 3: MONTH 15 CHURN PREDICTIONS")
    print("=" * 60)

    # Load historical data and Month 15 data
    churn_data_df = churn_data["churn_data_df"]

    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test_features_cleaned.csv"
    )

    # Prepare all historical training features
    X_final = churn_data_df[FEATURE_COLUMNS].copy()

    y_final = churn_data_df["churned_next_month"].copy()

    X_final["avg_rating"] = (
        X_final["avg_rating"].fillna(3.7)
    )

    X_final["avg_rating_missing_flag"] = (
        X_final["avg_rating_missing_flag"]
        .map({"No": 0, "Yes": 1})
    )

    # Prepare Month 15 features
    X_month15 = test_df[FEATURE_COLUMNS].copy()

    X_month15["avg_rating"] = (
        X_month15["avg_rating"].fillna(3.7)
    )

    X_month15["avg_rating_missing_flag"] = (
        X_month15["avg_rating_missing_flag"]
        .map({"No": 0, "Yes": 1})
    )

    print("Historical training shape:", X_final.shape)
    print("Month 15 prediction shape:", X_month15.shape)

    print(
        "Historical missing values:",
        X_final.isnull().sum().sum()
    )

    print(
        "Month 15 missing values:",
        X_month15.isnull().sum().sum()
    )

    assert X_final.isnull().sum().sum() == 0
    assert X_month15.isnull().sum().sum() == 0

    # Train final Gradient Boosting model
    final_gb_model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    print("\nTraining final model on all historical records...")

    final_gb_model.fit(X_final, y_final)

    print("Final model training completed.")

    # Generate Month 15 probabilities
    churn_probabilities = (
        final_gb_model.predict_proba(X_month15)[:, 1]
    )

    selected_threshold = 0.15

    predictions_df = pd.DataFrame({
        "customer_id": test_df["customer_id"].values,
        "churn_probability": churn_probabilities
    })

    predictions_df["predicted_churn"] = (
        predictions_df["churn_probability"]
        >= selected_threshold
    ).astype(int)

    predictions_df["risk_status"] = np.where(
        predictions_df["predicted_churn"] == 1,
        "At Risk",
        "Not At Risk"
    )

    # Save predictions
    predictions_df.to_csv(
        OUTPUT_DIR / "month15_churn_predictions.csv",
        index=False
    )

    # Save the model and its metadata
    model_bundle = {
        "model": final_gb_model,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": selected_threshold,
        "rating_median": 3.7,
        "model_name": "HistGradientBoostingClassifier"
    }

    joblib.dump(
        model_bundle,
        PROJECT_ROOT / "models" / "final_churn_model.joblib"
    )

    print("\nMONTH 15 RISK DISTRIBUTION")
    print(predictions_df["risk_status"].value_counts())

    print("\nRisk percentages:")
    print(
        predictions_df["risk_status"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nAverage churn probability:")
    print(round(predictions_df["churn_probability"].mean(), 6))

    print("\nSaved predictions:")
    print(OUTPUT_DIR / "month15_churn_predictions.csv")

    print("\nSaved model:")
    print(PROJECT_ROOT / "models" / "final_churn_model.joblib")

    assert len(predictions_df) == 8763
    assert predictions_df["customer_id"].nunique() == 8763
    assert predictions_df["churn_probability"].between(0, 1).all()
    assert predictions_df["risk_status"].notna().all()

    print("\nMONTH 15 PREDICTION VALIDATION PASSED")

    return predictions_df
