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

**Objective:** Assess the quality of all five input datasets, identify data problems, preserve useful information, and prepare reliable datasets for subsequent modelling.

#### 2.1 Dataset Audit

Five datasets were inspected and prepared.

| Dataset | Final Shape |
|---|---:|
| Customer information | 20,447 × 11 |
| Monthly activity | 153,346 × 20 |
| Historical churn labels | 118,670 × 3 |
| Daily city orders | 6,192 × 7 |
| Month 15 test features | 8,763 × 14 |

The audit examined missing values, duplicate records, invalid values, date consistency, data types, and unusual observations.

The historical churn-label dataset contained no missing values or duplicate customer-month combinations.

#### 2.2 Important Data Quality Findings

**Customer information**

- 60 records contained household size value 99. These were marked as Unknown rather than treated as valid household sizes.
- 58 signup dates were flagged as Suspicious.
- No duplicate customer IDs were found.

**Monthly activity**

- 310 exact duplicate rows were removed, leaving 153,346 records.
- 80,607 last-login dates were flagged as out of range, and 113 were missing.
- 141,907 records had login-month mismatches.
- 8,634 zero-session login records were flagged for review.
- 3,300 negative delivery-delay records were identified as invalid.
- Eight unusually high app-session records were flagged.
- 7,168 order values and 15,052 discount values were flagged by the IQR outlier review.
- 72,119 average ratings were missing.

**Daily city orders**

- 11 exact duplicate rows were removed.
- Six missing Kochi records, from August 15 to August 20, 2025, were represented by placeholder records with a missing-record indicator.
- Two zero-order observations were retained. No negative orders were found.

**Month 15 test features**

- 335 historical login-date mismatches and 44 missing login dates were identified.
- 3,909 average ratings were missing.
- 133 order values exceeded ₹10,000 and were retained for prediction after being identified during the audit.
- 409 zero-order records were found; these had no non-zero order value.

#### 2.3 Data Cleaning Decisions

The project used different handling methods depending on the type of problem:

1. Exact duplicate records were removed where appropriate.
2. Suspicious dates and invalid values were retained with status indicators when removing them could lose useful information.
3. Missing average ratings were preserved in the cleaned datasets and accompanied by a missing-rating indicator.
4. Missing Kochi city-date records were explicitly marked rather than interpreted as zero demand.
5. IQR outliers were flagged for review instead of automatically deleting or changing their original financial values.

For churn modelling, missing ratings were later imputed using the training-set median of 3.7. For customer segmentation, customer-level rating and delivery-delay information was imputed using the median values calculated during segmentation preparation.

This separation allowed the audit to preserve original data while applying appropriate preprocessing for individual modelling tasks.

#### 2.4 Issues Log and Business Impact

A separate issues log was created at:

`reports/data_issues_log.csv`

It contains 20 issue entries across four datasets, with five columns:

- Dataset
- Problem found
- Number of affected records
- Handling or action taken
- Business or modelling impact

The counts in the log describe individual quality conditions and may overlap. They should not be added together to estimate the number of unique affected records.

The audit highlights three important risks:

- Incorrect or inconsistent login dates can affect engagement interpretation.
- Missing ratings can reduce information available for customer satisfaction analysis.
- Extreme order values and discounts can distort financial summaries and customer-value decisions.

**Phase 1 outcome:** Five datasets were audited and prepared. The resulting cleaned datasets and quality indicators were used as inputs to the segmentation, churn, forecasting, and retention phases.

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

#### Month 15 Persona Coverage

During Streamlit integration, customer IDs from the Month 15 test dataset were compared with the Phase 2 segmentation output.

| Persona Coverage | Customers | Share |
|---|---:|---:|
| Customers with a historical persona | 8,164 | 93.16% |
| Customers without a historical persona | 599 | 6.84% |
| Total Month 15 customers | 8,763 | 100.00% |

The investigation confirmed that all 599 customers without personas also had zero historical monthly activity records. Phase 2 creates customer-level features by aggregating historical monthly activity and uses an inner join with customer profiles. Therefore, customers without historical activity cannot be assigned to one of the five historical K-Means personas using this methodology.

These customers were not given an artificial cluster assignment. The Streamlit application displays **"No historical persona"** and explains the lack of historical activity. Their Month 15 churn probability and voucher decision remain available.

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
