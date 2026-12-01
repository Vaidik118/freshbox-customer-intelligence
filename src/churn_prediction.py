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
    Train three churn models and evaluate them
    using the original notebook methodology.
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

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix
    )

    from sklearn.inspection import permutation_importance

    print("\n" + "=" * 60)
    print("PHASE 3: CHURN MODEL TRAINING")
    print("=" * 60)

    X_train = churn_data["X_train"]
    y_train = churn_data["y_train"]

    X_val = churn_data["X_val"]
    y_val = churn_data["y_val"]

    X_test = churn_data["X_test"]
    y_test = churn_data["y_test"]

    # Original model configurations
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

    thresholds = {
        "Logistic Regression": 0.65,
        "Random Forest": 0.30,
        "Gradient Boosting": 0.15
    }

    validation_results = []
    test_results = []

    validation_probabilities = {}
    test_probabilities = {}

    # Train models and evaluate validation data
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        validation_probabilities[name] = val_prob

        threshold = thresholds[name]
        val_pred = (val_prob >= threshold).astype(int)

        validation_results.append({
            "Model": name,
            "Threshold": threshold,
            "ROC_AUC": roc_auc_score(y_val, val_prob),
            "PR_AUC": average_precision_score(y_val, val_prob),
            "Precision": precision_score(
                y_val, val_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, val_pred, zero_division=0
            ),
            "F1_Score": f1_score(
                y_val, val_pred, zero_division=0
            ),
            "Accuracy": accuracy_score(y_val, val_pred)
        })

        print(
            f"{name} validation PR-AUC:",
            round(average_precision_score(y_val, val_prob), 4)
        )

        # Evaluate the untouched Month 14 test data
        test_prob = model.predict_proba(X_test)[:, 1]
        test_probabilities[name] = test_prob

        test_pred = (test_prob >= threshold).astype(int)

        test_results.append({
            "Model": name,
            "Threshold": threshold,
            "ROC_AUC": roc_auc_score(y_test, test_prob),
            "PR_AUC": average_precision_score(y_test, test_prob),
            "Precision": precision_score(
                y_test, test_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, test_pred, zero_division=0
            ),
            "F1_Score": f1_score(
                y_test, test_pred, zero_division=0
            ),
            "Accuracy": accuracy_score(y_test, test_pred)
        })

    # Save validation and test comparisons
    validation_df = pd.DataFrame(validation_results)
    test_df = pd.DataFrame(test_results)

    validation_df = validation_df.sort_values(
        "PR_AUC", ascending=False
    )

    test_df = test_df.sort_values(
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

    print("\nMONTH 14 TEST MODEL COMPARISON")
    print(test_df.round(4).to_string(index=False))

    # Gradient Boosting test predictions
    gb_model = models["Gradient Boosting"]

    gb_test_prob = test_probabilities["Gradient Boosting"]

    selected_threshold = thresholds["Gradient Boosting"]

    gb_test_pred = (
        gb_test_prob >= selected_threshold
    ).astype(int)

    matrix = confusion_matrix(y_test, gb_test_pred)

    print("\nGRADIENT BOOSTING TEST CONFUSION MATRIX")
    print(matrix)

    pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ).to_csv(
        OUTPUT_DIR / "churn_confusion_matrix.csv"
    )

    # Permutation feature importance on validation data
    print("\nCalculating permutation feature importance...")

    importance = permutation_importance(
        gb_model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance": importance.importances_mean
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "churn_feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE")
    print(importance_df.round(4).to_string(index=False))

    # Error analysis for Gradient Boosting
    error_df = X_test.copy()

    error_df["actual_churn"] = y_test.values
    error_df["predicted_churn"] = gb_test_pred
    error_df["churn_probability"] = gb_test_prob

    error_df["prediction_result"] = "Correct"

    error_df.loc[
        (error_df["actual_churn"] == 0) &
        (error_df["predicted_churn"] == 1),
        "prediction_result"
    ] = "False Positive"

    error_df.loc[
        (error_df["actual_churn"] == 1) &
        (error_df["predicted_churn"] == 0),
        "prediction_result"
    ] = "False Negative"

    error_df.to_csv(
        OUTPUT_DIR / "churn_error_analysis.csv",
        index=False
    )

    print("\nERROR ANALYSIS")
    print(
        error_df["prediction_result"]
        .value_counts()
        .to_string()
    )

    print("\nModel evaluation outputs saved.")

    return {
        "models": models,
        "validation_results": validation_df,
        "test_results": test_df,
        "feature_importance": importance_df,
        "gb_model": gb_model,
        "gb_threshold": selected_threshold
    }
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
