# FreshBox Customer Intelligence and Retention Strategy
## Technical and Strategic Report

### 1. Project Overview

FreshBox is a subscription-based food delivery business that wants to improve customer retention, understand customer behaviour, allocate marketing budgets, and plan city-level operations.

This project develops an end-to-end machine learning solution using five analytical phases:

1. Data cleaning and quality assessment.
2. Customer segmentation.
3. Churn prediction.
4. Daily city-level order forecasting.
5. Retention strategy and voucher optimization.

The final solution includes a Streamlit application that makes the analytical results accessible to marketing and business users.

The results documented below correspond to the completed pipeline run in the new project environment.

### 2. Phase 1 – Data Cleaning and Quality Assessment

Five datasets were audited and prepared.

| Dataset | Final Shape |
|---|---:|
| Customer information | 20,447 × 11 |
| Monthly activity | 153,346 × 20 |
| Historical churn labels | 118,670 × 3 |
| Daily city orders | 6,192 × 7 |
| Month 15 test features | 8,763 × 14 |

Important data-quality findings included:

- 310 duplicate monthly activity records were removed.
- 60 customer records had an invalid household-size value, preserved as unknown.
- 58 signup dates were flagged as suspicious.
- 3,300 delivery-delay records were flagged as invalid.
- 72,119 monthly activity ratings were missing.
- Six missing Kochi daily records were retained with a missing-record indicator.
- Month 15 test data contained 3,909 missing ratings and 44 missing login dates.

Rather than silently deleting questionable information, the project retained useful original values where possible and created quality-status indicators. Missing values were handled according to the requirements of each analytical phase.

### 3. Phase 2 – Customer Segmentation

**Objective:** Group customers according to their purchasing behaviour and engagement patterns.

The segmentation dataset contained 19,848 customers with historical activity.

The workflow included customer-level aggregation, missing-value treatment, log transformation of average order value, RobustScaler, and K-Means clustering.

Five clusters were selected for the final personas. The silhouette score was 0.2435, indicating modest cluster separation. The average Adjusted Rand Index across five random-seed comparisons was 0.9978. This measures consistency across initializations, not stability under resampling.

Final segments:

| Persona | Customers | Share |
|---|---:|---:|
| Regular / Engaged | 10,416 | 52.48% |
| Low-Engagement | 6,103 | 30.75% |
| Service and Payment Problems | 2,025 | 10.20% |
| High-Value | 1,073 | 5.41% |
| Inactive / Non-Purchasing | 231 | 1.16% |

The Month 14 historical churn analysis showed the highest segment churn rate in Service and Payment Problems (18.70%), followed by Low-Engagement (10.46%).

**Strategic interpretation:** Resolve customer service and payment issues, improve engagement among less-active customers, and maintain loyalty programmes for regular customers.

The High-Value segment has an unusually high average order-value figure. Extreme records should be reviewed before using this segment's average for financial planning.

### 4. Phase 3 – Churn Prediction

**Objective:** Estimate the probability that a customer will churn in the following month.

The modelling dataset was created by joining monthly activity with historical churn labels, producing 118,670 records.

Ten features were used:

- Orders
- Order value
- Discount used
- Skipped weeks
- Average rating
- Support tickets
- Delivery delays
- Payment failures
- App sessions
- Average-rating missing indicator

A time-based split was used to reduce leakage:

| Dataset | Snapshot Months | Records |
|---|---|---:|
| Training | Up to month 11 | 91,190 |
| Validation | Months 12–13 | 18,531 |
| Test | Month 14 | 8,949 |

Missing ratings were imputed using the training median of 3.7. The missing-rating indicator was encoded as a numeric feature.

Three models were compared: Logistic Regression, Random Forest, and HistGradientBoostingClassifier.

HistGradientBoostingClassifier was selected using validation PR-AUC.

**Month 14 test performance:**

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8016 |
| PR-AUC | 0.3175 |
| Precision | 0.2970 |
| Recall | 0.4875 |
| F1-score | 0.3691 |
| Accuracy | 0.8510 |

The selected classification threshold was 0.15.

Permutation feature importance identified app_sessions and avg_rating as the two strongest model-level signals. These are global feature-importance results, not individual explanations for a particular customer's prediction.

The final model was retrained on all 118,670 historical labelled records and applied to Month 15.

**Month 15 results:**

- Total customers: 8,763
- At Risk: 1,306
- Not At Risk: 7,457
- At-risk share: 14.9%
- Mean churn probability: 0.079655

**Strategic interpretation:** Use the risk scores to prioritise customer-retention reviews, rather than treating the predictions as certain churn outcomes.

### 5. Phase 4 – Daily City Order Forecasting

**Objective:** Estimate daily order demand for each city.

The cleaned daily dataset covered 12 cities. A global Random Forest regression model was developed using:

- Lag values for 1, 7, 14, and 28 days.
- Seven-day and 28-day rolling averages.
- Calendar features.
- City information.

The forecasting dataset contained 5,822 model-ready records.

The model was trained through May 3, 2026, and evaluated from May 4 to May 31, 2026, using 336 city-date validation records.

| Model | MAE | WAPE |
|---|---:|---:|
| Random Forest | 10.74 | 17.16% |
| Seasonal Naive | 14.01 | 22.39% |

The Random Forest reduced validation MAE by approximately 23.34% compared with the seasonal-naive baseline.

The final model generated 336 forecasts covering June 1–28, 2026, for 12 cities.

**Strategic interpretation:** City-level demand estimates can support historical capacity planning, staffing analysis, and supply planning. Before operational deployment, the model should be refreshed using the latest available data.

**Important:** June 2026 is a historical forecast period in this project, not an upcoming forecast period.

### 6. Phase 5 – Retention Strategy and Voucher Optimization

**Objective:** Select customers for retention vouchers while staying within the marketing budget.

The retention strategy used the following assumptions:

| Parameter | Value |
|---|---:|
| Voucher cost | ₹200 |
| Monthly budget | ₹2,00,000 |
| Assumed voucher effectiveness | 30% |
| Retention period | 6 months |
| Profit margin | 25% |
| Maximum vouchers | 1,000 |

Monthly profit was estimated as order value multiplied by the assumed profit margin.

Expected retained profit was calculated using churn probability, assumed voucher effectiveness, retention period, and monthly profit. Voucher cost was then subtracted to obtain expected net value.

Only customers with positive expected net value were eligible. Eligible customers were ranked, and the top 1,000 were selected.

**Month 15 selection:**

- Customers analysed: 8,763
- Eligible customers: 1,258
- Selected customers: 1,000
- Total voucher spending: ₹2,00,000
- Expected net value: ₹2,59,758.91

**Sensitivity analysis:**

| Effectiveness | Eligible Customers | Selected Customers |
|---|---:|---:|
| 10% | 198 | 198 |
| 20% | 709 | 709 |
| 30% | 1,258 | 1,000 |
| 40% | 1,801 | 1,000 |
| 50% | 2,322 | 1,000 |

**Historical Month 14 evaluation:**

The historical selection was tested using out-of-sample Month 14 churn probabilities and actual churn labels.

- Selected customers: 1,000
- Actual churners among selected customers: 255
- Selected churn rate: 25.50%
- Overall churn rate: 8.94%
- Estimated retained profit: ₹4,31,293.50
- Voucher spending: ₹2,00,000
- Estimated net value: ₹2,31,293.50

Across 500 random-allocation simulations, average estimated net value was approximately −₹1,00,151.36.

These comparisons are model-based estimates under assumed voucher effectiveness. They do not prove that vouchers caused customers to remain. A randomised experiment is required to measure actual incremental retention and profitability.

### 7. Streamlit Application

The final application contains two interactive pages.

**Customer Intelligence page**

Marketing users can enter a customer ID and view:

- Customer profile and city.
- Customer persona, when historical segmentation is available.
- Churn probability and risk status.
- Voucher selection decision.
- Expected net value.
- Potential customer risk signals.

The risk indicators use simple comparisons against Month 15 cohort medians. They are not SHAP explanations or exact explanations of the prediction.

Some Month 15 customers do not have a matching Phase 2 persona. The application displays "Persona not available" for those customers instead of assigning an unsupported segment.

**City Order Forecast page**

Users can:

- Select one of the 12 cities.
- View predicted daily orders.
- Explore an interactive forecast chart.
- View city-level validation metrics.
- Download the selected city's forecast CSV.

The page identifies June 2026 as historical forecast analysis.

### 8. Technical Architecture and Reproducibility

The project separates processing, modelling, application code, and generated outputs.

| Component | Purpose |
|---|---|
| `src/data_cleaning.py` | Phase 1 data preparation |
| `src/segmentation.py` | Phase 2 customer personas |
| `src/churn_prediction.py` | Phase 3 churn modelling |
| `src/forecasting.py` | Phase 4 demand forecasting |
| `src/retention.py` | Phase 5 voucher strategy |
| `run_pipeline.py` | Complete pipeline execution |
| `app/app.py` | Customer Intelligence page |
| `app/pages/1_City_Order_Forecast.py` | Forecast page |
| `requirements.txt` | Pinned dependencies |

The complete pipeline can be rebuilt using one command:

`python run_pipeline.py`

The application is launched using:

`streamlit run app/app.py`

The project uses a Python virtual environment and pinned package versions in `requirements.txt`. Raw input CSVs are kept separate from generated files and are excluded from Git tracking.

### 9. Business Strategy and Next Steps

The following actions are recommended:

1. **Run a controlled voucher pilot.** Randomly assign eligible customers to treatment and control groups to estimate incremental retention.
2. **Track campaign outcomes.** Monitor voucher redemption, repeat orders, contribution margin, and actual customer retention.
3. **Prioritise service recovery.** Investigate payment failures, delivery delays, and support complaints in the highest-churn persona.
4. **Review unusual customer values.** Validate extreme order-value records before using customer averages for investment or budget decisions.
5. **Refresh forecasts.** Retrain and validate demand models with newer observations before using them for live planning.
6. **Monitor model quality.** Track churn precision, recall, PR-AUC, false positives, and false negatives as customer behaviour changes.
7. **Improve customer explanations.** Consider validated local explanation methods before presenting individual model explanations to marketing users.

### 10. Limitations

- Churn predictions are probabilistic and contain false positives and false negatives.
- K-Means produced modest silhouette separation.
- Seed stability does not establish stability across new customer samples.
- Voucher effectiveness, retention duration, and profit margin are assumptions.
- Historical retention evaluation is not a causal experiment.
- The city forecast is limited to the historical validation and forecast periods.
- Some customers lack historical persona assignments.
- Unusual customer-value observations require business review.

### 11. Conclusion

The FreshBox project demonstrates a complete machine learning workflow from data quality assessment to business decision support.

Customer segmentation identifies meaningful behavioural groups, churn modelling prioritises customers for review, demand forecasting estimates city-level orders, and the retention strategy ranks customers within a defined voucher budget.

The Streamlit application makes these outputs accessible to business users, while the reproducible pipeline supports rebuilding the analysis from raw data.

The recommended next step is to validate the retention strategy through a controlled pilot and refresh the models with recent data before using the system for live business decisions.
