from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]


st.set_page_config(
    page_title="FreshBox Customer Intelligence",
    page_icon="🥗",
    layout="wide"
)


@st.cache_data
def load_data():
    """Load the processed customer and model output files."""

    data = {
        "customers": pd.read_csv(
            PROJECT_ROOT / "data/processed/customers_cleaned.csv"
        ),
        "test_features": pd.read_csv(
            PROJECT_ROOT / "data/processed/test_features_cleaned.csv"
        ),
        "segments": pd.read_csv(
            PROJECT_ROOT / "outputs/customer_segments_final.csv"
        ),
        "predictions": pd.read_csv(
            PROJECT_ROOT / "outputs/month15_churn_predictions.csv"
        ),
        "retention": pd.read_csv(
            PROJECT_ROOT / "outputs/retention_decisions.csv"
        ),
        "vouchers": pd.read_csv(
            PROJECT_ROOT / "outputs/voucher_selection_details.csv"
        ),
        "feature_importance": pd.read_csv(
            PROJECT_ROOT / "outputs/churn_feature_importance.csv"
        ),
        "risk_threshold": float(
            joblib.load(
                PROJECT_ROOT / "models/final_churn_model.joblib"
            ).get("threshold", 0.15)
        ),
    }

    return data


def find_customer(dataframe, customer_id):
    """Find one customer record by customer ID."""

    result = dataframe[
        dataframe["customer_id"] == customer_id
    ]

    if result.empty:
        return None

    return result.iloc[0]


def show_risk_reasons(customer_features, data):
    """
    Show rule-based customer risk indicators.

    These are descriptive signals, not SHAP explanations
    or exact explanations of the model prediction.
    """

    st.subheader("Potential Risk Signals")

    importance_df = data["feature_importance"]

    importance_map = dict(
        zip(
            importance_df["Feature"],
            importance_df["Importance"]
        )
    )

    cohort = data["test_features"]

    indicators = []

    # Low app engagement
    median_sessions = cohort["app_sessions"].median()

    if customer_features["app_sessions"] < median_sessions:
        indicators.append((
            importance_map.get("app_sessions", 0),
            "Low app engagement",
            f"App sessions: {customer_features['app_sessions']:.0f}; "
            f"Month 15 median: {median_sessions:.1f}"
        ))

    # Low customer rating
    rating = customer_features["avg_rating"]
    median_rating = cohort["avg_rating"].median()

    if pd.notna(rating) and rating < median_rating:
        indicators.append((
            importance_map.get("avg_rating", 0),
            "Below-average customer rating",
            f"Rating: {rating:.2f}; "
            f"Month 15 median: {median_rating:.2f}"
        ))

    # Missing rating
    if customer_features["avg_rating_missing_flag"] == "Yes":
        indicators.append((
            importance_map.get("avg_rating_missing_flag", 0),
            "Customer rating unavailable",
            "The model used the training median of 3.7."
        ))

    # More skipped weeks
    median_skipped = cohort["skipped_weeks"].median()

    if customer_features["skipped_weeks"] > median_skipped:
        indicators.append((
            importance_map.get("skipped_weeks", 0),
            "More skipped weeks",
            f"Skipped weeks: {customer_features['skipped_weeks']}; "
            f"Month 15 median: {median_skipped:.1f}"
        ))

    # Delivery delays
    if customer_features["delivery_delays"] > 0:
        indicators.append((
            importance_map.get("delivery_delays", 0),
            "Delivery delays recorded",
            f"Delivery delays: {customer_features['delivery_delays']}"
        ))

    # Payment failures
    if customer_features["payment_failures"] > 0:
        indicators.append((
            importance_map.get("payment_failures", 0),
            "Payment failures recorded",
            f"Payment failures: {customer_features['payment_failures']}"
        ))

    # Support tickets
    if customer_features["support_tickets"] > 0:
        indicators.append((
            importance_map.get("support_tickets", 0),
            "Customer support requests",
            f"Support tickets: {customer_features['support_tickets']}"
        ))

    indicators.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if indicators:
        for _, title, description in indicators[:3]:
            st.markdown(f"**{title}**")
            st.caption(description)
    else:
        st.info(
            "No risk indicators were flagged by these simple rules. "
            "The churn model may still identify risk from combinations "
            "of customer features."
        )

    st.caption(
        "Note: These indicators compare customer values with the "
        "Month 15 customer cohort. They are not individual SHAP "
        "explanations from the churn model."
    )


# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

st.title("🥗 FreshBox Customer Intelligence")

st.write(
    "Customer-level insights for marketing and retention decisions."
)

st.caption(
    "Customer analysis based on Month 15 test data. "
    "Churn predictions and voucher recommendations are model-based estimates."
)

try:
    data = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# OVERALL BUSINESS SUMMARY
# --------------------------------------------------

predictions = data["predictions"]

total_customers = len(predictions)

at_risk_customers = (
    predictions["risk_status"] == "At Risk"
).sum()

selected_vouchers = len(data["vouchers"])

total_budget = selected_vouchers * 200

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Customers Analysed",
    f"{total_customers:,}"
)

col2.metric(
    "Customers At Risk",
    f"{at_risk_customers:,}"
)

col3.metric(
    "Voucher Recipients",
    f"{selected_vouchers:,}"
)

col4.metric(
    "Voucher Budget Used",
    f"₹{total_budget:,.0f}"
)


st.divider()


# --------------------------------------------------
# CUSTOMER SEARCH
# --------------------------------------------------

st.header("Customer Lookup")

with st.form("customer_search_form"):

    customer_input = st.text_input(
        "Enter Customer ID",
        placeholder="Example: FB120070"
    )

    search_button = st.form_submit_button(
        "Search Customer"
    )


if search_button:

    customer_id = customer_input.strip().upper()

    if not customer_id:

        st.warning("Please enter a customer ID.")

    else:

        # Get customer records from each dataset
        customer = find_customer(
            data["customers"],
            customer_id
        )

        segment = find_customer(
            data["segments"],
            customer_id
        )

        prediction = find_customer(
            data["predictions"],
            customer_id
        )

        customer_features = find_customer(
            data["test_features"],
            customer_id
        )

        retention = find_customer(
            data["retention"],
            customer_id
        )

        voucher = find_customer(
            data["vouchers"],
            customer_id
        )

        # Check whether customer exists
        if customer is None or prediction is None:

            st.error(
                f"Customer ID {customer_id} was not found "
                "in the Month 15 customer dataset."
            )

        else:

            st.success(
                f"Customer {customer_id} found."
            )

            st.divider()

            # --------------------------------------
            # CUSTOMER PROFILE
            # --------------------------------------

            st.subheader("Customer Profile")

            col1, col2, col3 = st.columns(3)

            col1.write("**Customer ID**")
            col1.write(customer_id)

            col1.write("**City**")
            col1.write(customer["city"])

            col1.write("**Age Band**")
            col1.write(customer["age_band"])

            col2.write("**Plan Type**")
            col2.write(customer["plan_type"])

            col2.write("**Diet Preference**")
            col2.write(customer["diet_preference"])

            col2.write("**Acquisition Channel**")
            col2.write(customer["acquisition_channel"])

            col3.write("**City Tier**")
            col3.write(customer["city_tier"])

            col3.write("**Household Size**")
            col3.write(customer["household_size"])

            col3.write("**Signup Date**")
            col3.write(customer["signup_date"])

            st.divider()

            # --------------------------------------
            # PERSONA AND CHURN RISK
            # --------------------------------------

            st.subheader("Customer Persona and Churn Risk")

            col1, col2, col3 = st.columns(3)

            persona_mapping_available = not data["segments"].empty

            if not persona_mapping_available:
                persona = "Mapping not generated"
            elif segment is not None:
                persona = segment["customer_segment"]
            else:
                persona = "No historical persona"

            col1.metric(
                "Customer Persona",
                persona
            )

            probability = prediction["churn_probability"]

            col2.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            col3.metric(
                "Risk Status",
                prediction["risk_status"]
            )

            if not persona_mapping_available:

                st.warning(
                    "The corrected customer-level persona mapping has not "
                    "been generated yet. Run `python run_pipeline.py` after "
                    "placing the required source datasets in data/raw. Churn "
                    "predictions and voucher decisions remain available."
                )

            elif persona == "No historical persona":

                st.info(
                    "No historical monthly activity was available "
                    "for this customer during Phase 2 segmentation. "
                    "The five personas were created using customers "
                    "with historical monthly records. This customer "
                    "can still have a Month 15 churn prediction and "
                    "voucher decision."
                )

            if prediction["risk_status"] == "At Risk":

                st.warning(
                    "This customer is classified as At Risk "
                    f"at the selected {data['risk_threshold']:.3f} churn threshold."
                )

            else:

                st.success(
                    "This customer is currently classified as Not At Risk."
                )

            st.divider()

            # --------------------------------------
            # VOUCHER DECISION
            # --------------------------------------

            st.subheader("Retention and Voucher Decision")

            col1, col2 = st.columns(2)

            if voucher is not None:

                col1.success("Voucher Decision: SELECTED")

                col1.write(
                    f"Selection Rank: {int(voucher['selection_rank'])}"
                )

                col1.write(
                    f"Voucher Amount: ₹{200:,.0f}"
                )

            else:

                if retention["expected_net_value"] > 0:

                    col1.warning(
                        "Voucher Decision: ELIGIBLE BUT NOT SELECTED"
                    )

                    col1.write(
                        "This customer had positive expected net value "
                        "but was outside the top 1,000 selections "
                        "under the budget limit."
                    )

                else:

                    col1.info(
                        "Voucher Decision: NOT SELECTED"
                    )

                    col1.write(
                        "Expected net value was not positive "
                        "under the current business assumptions."
                    )

            col2.metric(
                "Expected Net Value",
                f"₹{retention['expected_net_value']:,.2f}"
            )

            col2.metric(
                "Monthly Profit Estimate",
                f"₹{retention['monthly_profit']:,.2f}"
            )

            st.caption(
                "Voucher calculations assume ₹200 voucher cost, "
                "30% effectiveness, six retention months, and "
                "25% profit margin."
            )

            st.divider()

            # --------------------------------------
            # CUSTOMER RISK SIGNALS
            # --------------------------------------

            show_risk_reasons(
                customer_features,
                data
            )
