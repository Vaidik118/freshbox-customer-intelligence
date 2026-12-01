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

**Objective:** Identify groups of customers with similar purchasing, engagement, satisfaction, and service behaviour. The purpose was to convert customer-level activity into understandable personas that marketing teams can use for targeted campaigns.

#### 3.1 Customer-Level Feature Preparation

The segmentation process started with the cleaned customer profiles and monthly activity datasets from Phase 1.

Monthly activity was aggregated by customer ID to create nine behavioural features:

- Active months: number of distinct months with activity.
- Average orders: mean monthly orders.
- Average order value: mean monthly order value.
- Average skipped weeks.
- Average customer rating.
- Average support tickets.
- Average delivery delays.
- Average payment failures.
- Average app sessions.

The aggregated features were merged with customer profiles using an inner join. This produced 19,848 customers from the customer master dataset of 20,447 records. The difference occurred because 599 customer profiles had no matching historical monthly activity.

Two additional indicators, `rating_missing` and `delivery_delay_missing`, were created to record missing customer-level information. Missing average ratings were imputed using the customer-level median of 3.5625. Missing average delivery delays were imputed using the median of approximately 0.1429.

Average order value was transformed using `log1p` to reduce the influence of highly skewed values. RobustScaler was then applied to the nine clustering features. Robust scaling was selected because customer spending and activity variables contained unusually large values that could affect distance-based clustering.

#### 3.2 Clustering Experiments

K-Means was used to identify customer groups. The experiments tested values of K from 2 to 10.

Each experiment used:
- `random_state=42`
- `n_init=10`
- Silhouette-score sampling of 3,000 records with `random_state=42`

The inertia and silhouette results were:

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 107,455.77 | 0.2170 |
| 3 | 93,960.86 | 0.2280 |
| 4 | 81,541.08 | 0.2172 |
| 5 | 71,461.03 | 0.2435 |
| 6 | 64,847.65 | 0.2167 |
| 7 | 60,786.82 | 0.1638 |
| 8 | 57,660.75 | 0.1639 |
| 9 | 55,099.04 | 0.1610 |
| 10 | 52,885.38 | 0.1562 |

Inertia decreased as K increased, which is expected because additional clusters reduce within-cluster distances. Therefore, inertia alone was not used to select the final number of clusters.

K=5 achieved the highest silhouette score of 0.2435 among the tested values. K=3 was also examined as a simpler alternative and achieved a score of 0.2280. Candidate assignments and cluster profiles for both K=3 and K=5 were exported for comparison.

**Selection decision:** K=5 was selected because it had the strongest measured silhouette score among the tested options and produced five interpretable groups with different business needs. Although the score was modest, the five-group solution provided more actionable distinctions than the three-group alternative.

#### 3.3 Final Personas and Behavioural Interpretation

The selected K=5 model produced the following customer distribution:

| Persona | Cluster | Customers | Share |
|---|---:|---:|---:|
| Regular / Engaged | 2 | 10,416 | 52.48% |
| Low-Engagement | 1 | 6,103 | 30.75% |
| Service and Payment Problems | 3 | 2,025 | 10.20% |
| High-Value | 4 | 1,073 | 5.41% |
| Inactive / Non-Purchasing | 0 | 231 | 1.16% |

The cluster numbers are technical K-Means labels. Persona names were assigned after examining the behavioural profiles.

**Regular / Engaged:** This is the largest group. Customers averaged 8.81 active months, 2.97 monthly orders, a rating of 3.70, and 8.57 app sessions. The suggested action is loyalty rewards and referral campaigns.

**Low-Engagement:** Customers averaged 6.43 active months, 1.72 orders, 1.86 skipped weeks, and 3.53 app sessions. Their average rating was 3.36. Personalised offers and engagement campaigns are recommended.

**Service and Payment Problems:** This group averaged 0.51 support tickets and 0.42 payment failures per month, the highest levels among the five groups. Its average rating was 3.43. The recommended action is to improve payment reliability and customer support.

**High-Value:** This group had the highest average active months at 10.63 and 2.75 average orders. Its reported average order value was ₹94,130.81, substantially higher than the other groups. Premium offers and retention activities were recommended, but the unusually high order-value figure requires record-level review before financial decisions are made.

**Inactive / Non-Purchasing:** Customers averaged only 1.48 active months, zero average orders, zero average order value, and 1.52 app sessions. Re-engagement campaigns are recommended.

The persona counts were checked against the actual K-Means cluster assignments before the final segment file was saved. The outputs include `customer_segments_final.csv`, `customer_personas.csv`, `segment_profile.csv`, `segment_churn_rates.csv`, and `customer_persona_sheet.csv`.

#### 3.4 Historical Churn Evidence by Persona

To understand the business relevance of the personas, the final customer segments were joined with the historical Month 14 churn labels.

The Month 14 label dataset contained 8,949 records and 8,949 unique customers. All 8,949 records matched a customer segment in this analysis.

The observed churn rates were:

| Persona | Month 14 Churn Rate |
|---|---:|
| Service and Payment Problems | 18.70% |
| Low-Engagement | 10.46% |
| Inactive / Non-Purchasing | 9.63% |
| Regular / Engaged | 7.78% |
| High-Value | 7.22% |

Service and Payment Problems had the highest observed churn rate. This supports prioritising payment reliability, delivery experience, and customer support for that group. Low-Engagement customers are another useful target for personalised engagement campaigns.

These rates are descriptive historical results. They do not prove that persona membership causes churn, and they should not be interpreted as future churn probabilities for individual customers.

#### 3.5 Clustering Consistency Check

The selected K=5 configuration was also tested using five random seeds: 21, 42, 100, 123, and 2026. Each run used `n_init=10`.

Adjusted Rand Index was calculated by comparing the clustering labels from seed 21 with the results from each other seed.

| Seed Comparison | Adjusted Rand Index |
|---|---:|
| 21 vs 42 | 0.9973 |
| 21 vs 100 | 0.9982 |
| 21 vs 123 | 0.9981 |
| 21 vs 2026 | 0.9976 |

The average ARI was 0.9978. This indicates that the clustering assignments were highly consistent across these initialisation settings on the same dataset. It does not establish stability under customer resampling, new data, or changing business conditions.

#### 3.6 Month 15 Persona Coverage

During application integration, customer IDs from the Month 15 test dataset were compared with Phase 2 segment assignments.

| Persona Coverage | Customers | Share |
|---|---:|---:|
| Customers with a historical persona | 8,164 | 93.16% |
| Customers without a historical persona | 599 | 6.84% |
| Total Month 15 customers | 8,763 | 100.00% |

All 599 customers without a persona were confirmed to have zero historical monthly activity records. The Phase 2 inner join therefore could not create historical behavioural features for them.

No artificial cluster assignments were created. The Streamlit app displays **"No historical persona"** for these customers while still showing their Month 15 churn probabilities and voucher decisions.

#### 3.7 Limitations and Strategic Outcome

The silhouette score of 0.2435 indicates modest cluster separation. Some customers may share characteristics across groups, so personas should be treated as practical marketing segments rather than perfectly distinct customer types.

The unusually high average order value in the High-Value group is another important limitation. It should be investigated at the transaction or customer-record level before the segment is used for high-value financial planning.

The seed-stability check measures consistency across K-Means initialisations, not generalisation to new customer samples. Personas should be reviewed periodically as customer behaviour changes.

**Phase 2 outcome:** Five behavioural personas were created for 19,848 customers, supported by cluster profiles, historical Month 14 churn rates, business actions, and a stability check. These segments provide a foundation for targeted customer engagement and retention strategies in the later phases.

### 4. Phase 3 – Churn Prediction

#### 4.1 Objective and prediction task

The objective of Phase 3 was to estimate the probability that each active customer in the test month would churn in the following month. The probability scores are used to identify customers who may need retention attention and to support targeted marketing decisions.

The training dataset was created by matching the historical customer activity records with the churn labels using customer ID and snapshot month. It contains 118,670 customer-month records. The overall churn rate in this historical labelled dataset was 8.26%, showing that churn is the minority class.

The final evaluation used a time-based split rather than a random split. This was important because the model is intended to predict future customer behaviour using past information.

| Dataset | Snapshot months | Records |
| --- | --- | ---: |
| Training | Months 3–11 | 91,190 |
| Validation | Months 12–13 | 18,531 |
| Historical test | Month 14 | 8,949 |

The Month 14 dataset was kept separate for final historical evaluation. After model evaluation, the selected model was retrained on all 118,670 labelled historical records before generating Month 15 predictions.

#### 4.2 Features and preprocessing

Ten features were selected from historical customer activity:

| Feature | Business meaning |
| --- | --- |
| `orders` | Number of customer orders |
| `order_value_inr` | Order value in INR |
| `discount_used_inr` | Discount amount used |
| `skipped_weeks` | Number of skipped weeks |
| `avg_rating` | Average customer rating |
| `support_tickets` | Number of support tickets |
| `delivery_delays` | Delivery delay measure |
| `payment_failures` | Number of payment failures |
| `app_sessions` | Customer app activity |
| `avg_rating_missing_flag` | Indicates whether the rating was missing |

The average rating was imputed using the training data median of 3.7. The missing-rating indicator was retained so that the model could also use information about missingness.

The feature list uses historical activity fields available at the prediction snapshot. The time-based split helps evaluate how the model performs when predicting later months.

#### 4.3 Class imbalance and evaluation metrics

Only a small proportion of historical records were labelled as churn. In this situation, accuracy alone is not a sufficient model-selection metric. A model can achieve high accuracy by predicting that most customers will not churn while missing many actual churners.

PR-AUC (Average Precision) was therefore used as the main model-comparison metric because it focuses on the positive churn class and the trade-off between precision and recall. ROC-AUC was also considered as a complementary measure of how well the model ranks churners above non-churners.

Precision measures how many customers flagged as at risk actually churned. Recall measures how many actual churners were identified. F1-score provides a balance between precision and recall at a selected threshold.

#### 4.4 Model comparison

Three classification models were trained and compared using the validation data:

1. Logistic Regression
2. Random Forest
3. HistGradientBoostingClassifier (Gradient Boosting)

The current reusable project pipeline produced the following validation results:

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1-score | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 0.15 | 0.7972 | 0.3083 | 0.2622 | 0.4756 | 0.3380 | 0.8394 |
| Logistic Regression | 0.65 | 0.7929 | 0.2937 | 0.2505 | 0.5069 | 0.3353 | 0.8267 |
| Random Forest | 0.30 | 0.7453 | 0.2189 | 0.1597 | 0.7459 | 0.2631 | 0.6397 |

Gradient Boosting was selected because it achieved the highest validation PR-AUC. Its validation F1-score was also slightly higher than Logistic Regression. Random Forest achieved higher recall at the selected threshold, but its precision was lower and it produced a much larger number of false alerts.

The model comparison therefore favoured Gradient Boosting as the most balanced option among the three evaluated models for this task.

#### 4.5 Decision threshold and at-risk rule

A probability threshold is required to convert a churn probability into a practical at-risk label.

The original notebook evaluated Gradient Boosting thresholds from 0.10 to 0.90 in increments of 0.05. The threshold comparison showed:

| Threshold | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| 0.10 | 0.2026 | 0.6990 | 0.3141 |
| 0.15 | 0.2614 | 0.4787 | 0.3382 |
| 0.20 | 0.3291 | 0.3392 | 0.3341 |
| 0.25 | 0.4059 | 0.2416 | 0.3029 |
| 0.30 | 0.4583 | 0.1790 | 0.2574 |

The threshold of 0.15 achieved the highest F1-score in the original notebook's tested threshold range. It was selected to balance the identification of churners with the number of customers flagged for intervention.

The operational rule is:

- Churn probability greater than or equal to 0.15: **At Risk**
- Churn probability below 0.15: **Not At Risk**

This is a validation-based operating threshold, not a guarantee that every flagged customer will churn. The threshold can be reconsidered if the business changes its retention budget, campaign capacity, or tolerance for missed churners.

The original notebook recorded a validation F1-score of 0.3382 at this threshold. The current reusable pipeline records 0.3380. The small numerical difference is retained transparently; the performance tables in this report use the current reusable pipeline results.

#### 4.6 Historical Month 14 test performance

The selected Gradient Boosting model was evaluated on the separate Month 14 holdout data. The current project run produced:

| Metric | Month 14 result |
| --- | ---: |
| ROC-AUC | 0.8016 |
| PR-AUC | 0.3175 |
| Precision | 0.2970 |
| Recall | 0.4875 |
| F1-score | 0.3691 |
| Accuracy | 0.8510 |

The confusion matrix was:

| | Predicted not at risk | Predicted at risk |
| --- | ---: | ---: |
| Actual not churned | 7,226 | 923 |
| Actual churned | 410 | 390 |

The model correctly identified 390 of the 800 actual churners. It missed 410 churners and incorrectly flagged 923 customers who did not churn in the labelled period. In total, 1,313 customers were flagged as at risk in this historical test set.

The result demonstrates that the model can identify a meaningful share of future churners, but it also generates false alerts. A risk score should therefore support prioritisation and further marketing review rather than be treated as a certain prediction.

#### 4.7 Churn drivers

Permutation importance was calculated on the validation data using average precision as the scoring metric. The results were:

| Feature | Permutation importance |
| --- | ---: |
| App sessions | 0.1433 |
| Average rating | 0.1237 |
| Delivery delays | 0.0217 |
| Order value | 0.0205 |
| Skipped weeks | 0.0148 |
| Payment failures | 0.0136 |
| Discount used | 0.0109 |
| Orders | 0.0102 |
| Support tickets | 0.0051 |
| Average-rating missing flag | 0.0048 |

App sessions and average rating were the two strongest features by a clear margin. Delivery delays, order value, skipped weeks and payment failures had smaller contributions to predictive performance.

These values show how much the model's validation performance depends on each feature when that feature is shuffled. They do not establish that a feature causes churn, and they do not explain an individual customer's prediction by themselves.

For business use, the results suggest monitoring changes in app engagement and customer ratings. Operational problems such as delivery delays and payment failures should also be monitored, even though their measured permutation importance was lower in this model.

#### 4.8 Where the model makes mistakes

The Month 14 error analysis contained 7,616 correct predictions, 923 false positives and 410 false negatives.

The median values of selected features for the three groups were:

| Prediction group | App sessions | Average rating | Skipped weeks | Delivery delays | Payment failures | Support tickets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct | 7 | 3.7 | 1 | 0 | 0 | 0 |
| False positive | 2 | 3.7 | 2 | 0 | 0 | 0 |
| False negative | 4 | 3.7 | 1 | 0 | 0 | 0 |

False positives had lower median app sessions and more skipped weeks than the correct-prediction group. These customers showed signs of lower engagement but did not churn in the labelled period. A reduction in engagement therefore does not always lead to immediate cancellation.

False negatives had a median of four app sessions and one skipped week. Their median rating was the same as the other groups. This indicates that some customers who eventually churn can still show moderate app activity and may not have an obvious pattern in these summary values.

The median comparison is a high-level diagnostic, not a complete explanation of every error. Customers can have different combinations of behaviour even when their group medians are similar. The model may also miss churners whose cancellation is driven by factors not represented in the selected historical features.

These errors matter for business decisions. False positives can lead to unnecessary marketing contact or voucher spending. False negatives mean that some customers who later churn may not receive timely retention attention. The retention workflow should therefore combine the probability score with campaign capacity, expected voucher value and human review.

#### 4.9 Month 15 predictions and business use

After historical evaluation, Gradient Boosting was retrained on all 118,670 labelled records. The final model generated churn probabilities for all 8,763 customers in the Month 15 test features.

Using the 0.15 threshold, the output contained:

| Month 15 result | Customers |
| --- | ---: |
| Total customers scored | 8,763 |
| At Risk | 1,306 |
| Not At Risk | 7,457 |
| At-risk share | 14.9% |
| Mean predicted churn probability | 0.0797 |

The predictions are saved in `outputs/month15_churn_predictions.csv`. The separate submission file `churn_test.csv` contains exactly two required columns: `customer_id` and `churn_probability`, with one prediction for each of the 8,763 test customers.

The Month 15 churn labels are not available locally, so actual Month 15 predictive performance cannot be calculated from this project data. The Month 14 labelled holdout results are reported as historical test performance; they must not be presented as a score on the hidden Month 15 evaluation data.

#### 4.10 Phase 3 outcome and limitations

Phase 3 delivers a reusable churn preparation and prediction script, model comparison outputs, feature-importance results, error-analysis output, Month 15 customer probabilities and the required two-column `churn_test.csv` file.

The main limitations are:

- The model uses the available historical activity features and cannot include unrecorded reasons for cancellation.
- Permutation importance is a global model interpretation method and does not prove causal relationships.
- The 0.15 threshold creates a substantial number of false positives, so marketing capacity and campaign costs should be considered before acting on every risk flag.
- The Month 15 hidden labels are unavailable, so its true predictive performance remains unknown.
- Prediction errors show that risk scores should support, rather than replace, business judgement.

Overall, Gradient Boosting provided the strongest validation PR-AUC among the evaluated models. The 0.15 operating threshold offers a practical starting point for identifying customers for retention attention, while the error analysis highlights the need to control unnecessary interventions and continue monitoring missed churners.

### 5. Phase 4 – Daily City Order Forecasting

#### 5.1 Objective and forecasting task

The objective of Phase 4 was to estimate daily order demand for each of the 12 cities. The forecasts provide information that can support demand planning, staffing, delivery capacity and inventory decisions.

The source daily city-order dataset covered the period from January 1, 2025, to May 31, 2026. After the data preparation and feature-generation steps, the forecasting dataset contained 5,822 model-ready records.

The forecasting task was treated as a time-series regression problem. A time-based split was used so that the model was trained on earlier dates and evaluated on later dates.

| Dataset | Period | Records |
| --- | --- | ---: |
| Training | Through May 3, 2026 | 5,486 |
| Validation | May 4–31, 2026 | 336 |

The validation dataset contained 28 dates for each of the 12 cities. This allowed the model to be assessed on a future period rather than on randomly selected historical observations.

#### 5.2 Feature engineering

The model used historical order patterns, rolling averages, calendar information and city information.

| Feature group | Features | Purpose |
| --- | --- | --- |
| Lag features | Lag 1, 7, 14 and 28 days | Capture recent and recurring order patterns |
| Rolling features | 7-day and 28-day rolling averages | Represent recent and longer-term demand levels |
| Calendar features | Weekday, day, month, weekend and week of year | Capture calendar-related demand variation |
| City features | City indicators | Allow the global model to learn differences between cities |

Lag features provide information about previous order volumes. Rolling averages smooth short-term fluctuations and help represent the recent demand level. Calendar features allow the model to learn recurring patterns associated with dates and days of the week.

A global model was used across all 12 cities rather than training a completely separate model for each city. City information was included as a model feature so that the model could learn city-level differences while using the combined historical dataset.

#### 5.3 Model selection and baseline comparison

A Random Forest Regressor was selected for forecasting. The model used 300 trees, a minimum of three samples per leaf, and random state 42.

A seasonal-naive model was also evaluated as a baseline. Comparing the machine-learning model with a simpler baseline helps determine whether the additional model complexity provides a useful improvement.

The validation results were:

| Model | MAE (orders) | WAPE |
| --- | ---: | ---: |
| Random Forest | 10.74 | 17.16% |
| Seasonal Naive | 14.01 | 22.39% |

Mean Absolute Error (MAE) measures the average absolute difference between actual and predicted order counts. It is expressed in the same unit as the target: orders.

Weighted Absolute Percentage Error (WAPE) measures total absolute prediction error relative to total actual demand. It provides an overall percentage-based measure across the validation records.

Both metrics were considered because MAE gives an understandable error in orders, while WAPE expresses the error relative to the overall demand volume. WAPE is useful when combining cities with different order volumes.

The Random Forest achieved lower error on both metrics. Compared with the seasonal-naive baseline, its MAE was approximately 23.34% lower and its WAPE was approximately 23.36% lower.

This validation result supports using Random Forest as the selected forecasting model for this project. It does not guarantee the same improvement in every future period.

#### 5.4 City-level validation performance

The validation results were also examined separately for each city.

| City | MAE (orders) | WAPE |
| --- | ---: | ---: |
| Ahmedabad | 8.55 | 17.34% |
| Bengaluru | 16.43 | 16.11% |
| Chennai | 7.79 | 13.41% |
| Delhi | 14.61 | 13.37% |
| Hyderabad | 13.96 | 17.98% |
| Indore | 5.57 | 20.02% |
| Jaipur | 6.65 | 16.81% |
| Kochi | 8.57 | 29.28% |
| Kolkata | 9.00 | 19.08% |
| Lucknow | 6.70 | 28.59% |
| Mumbai | 20.05 | 15.95% |
| Pune | 11.01 | 17.77% |

Chennai and Delhi had the lowest WAPE values, at 13.41% and 13.37%, respectively. Kochi and Lucknow had the highest WAPE values, at 29.28% and 28.59%.

Mumbai had the highest MAE at 20.05 orders, followed by Bengaluru at 16.43. These cities have larger absolute errors in order counts, so their demand forecasts deserve attention when planning capacity.

The difference between MAE and WAPE is important. A city can have a relatively high MAE because its order volume is larger, while its percentage error remains comparatively low. For example, Mumbai had the highest MAE but a WAPE of 15.95%.

The city-level results show that overall model performance does not mean every city is forecast equally accurately. Kochi and Lucknow should receive additional monitoring and local validation before the forecasts are used for high-impact operational decisions.

#### 5.5 Final forecast output

After model evaluation, the forecasting pipeline generated daily predictions for June 1 to June 28, 2026, for all 12 cities.

The final output is saved as `outputs/orders_forecast.csv` with the required columns:

- `date`
- `city`
- `predicted_orders`

The output was checked and contained:

| Validation check | Result |
| --- | ---: |
| Total forecast rows | 336 |
| Number of cities | 12 |
| Number of dates | 28 |
| First forecast date | June 1, 2026 |
| Last forecast date | June 28, 2026 |
| Missing values | 0 |
| Duplicate date-city combinations | 0 |

The sum of the predicted orders across all cities and dates was approximately 20,764.94 orders. This is a model-generated estimate for the complete 28-day forecast period, not an observed actual order total.

The output covers every expected date-city combination and is suitable for use by the Streamlit forecast page and the project pipeline.

#### 5.6 Business interpretation

City-level forecasts can help FreshBox plan operational resources according to expected demand.

Potential business uses include:

- **Staffing:** Estimate the number of delivery and support resources needed in each city.
- **Inventory planning:** Prepare ingredients and packaging based on expected order volumes.
- **Delivery capacity:** Identify dates and cities that may need additional delivery capacity.
- **Demand monitoring:** Compare actual daily orders with forecasts to identify unexpected increases or decreases.
- **City-level planning:** Give additional attention to cities with higher validation percentage errors.

The forecasts should be used as planning estimates rather than fixed targets. Actual demand can change due to promotions, holidays, weather, service disruptions and other events not represented in the model features.

#### 5.7 Limitations and future improvements

The forecasting model has several limitations:

- The available historical dataset covers a limited period and may not represent every future seasonal pattern.
- Unexpected events, promotions, holidays and local operational changes may affect demand but are not explicitly represented in the current feature set.
- Validation performance varies by city. Kochi and Lucknow have relatively high WAPE and require closer monitoring.
- The June 2026 forecast is a historical project output, not a forecast for an upcoming month.
- Forecast accuracy should be monitored by comparing predictions with actual orders as new data becomes available.

Future improvements could include adding promotion and holiday information, testing additional forecasting algorithms, evaluating longer validation windows, and retraining the model regularly as new daily order data becomes available.

#### 5.8 Phase 4 outcome

Phase 4 delivers a reusable forecasting script, model-versus-baseline validation metrics, city-level validation metrics and the required 336-row forecast file.

The Random Forest achieved a validation MAE of 10.74 orders and WAPE of 17.16%, improving on the seasonal-naive baseline. The final forecast covers 12 cities over June 1–28, 2026, with no missing or duplicate city-date records.

The results provide a useful starting point for city-level demand planning, with additional monitoring recommended for cities where validation errors are higher.

### 6. Phase 5 – Retention Strategy and Voucher Optimization

#### 6.1 Objective and business problem

The objective of Phase 5 was to convert the churn predictions into an actionable customer-retention decision.

A churn probability alone does not tell the marketing team which customers should receive a retention voucher. A customer may have a high churn probability but low order value, while another customer may have both a meaningful churn risk and higher potential business value.

The voucher strategy therefore combines three factors:

- Predicted probability of churn.
- Estimated customer profit based on order value.
- The assumed effectiveness and cost of a retention voucher.

The aim is to prioritize customers with positive expected net value while respecting the monthly marketing budget.

#### 6.2 Business assumptions

The selection strategy uses the following business assumptions:

| Parameter | Value | Explanation |
| --- | ---: | --- |
| Voucher cost | ₹200 | Cost of one customer voucher |
| Monthly budget | ₹2,00,000 | Maximum monthly voucher expenditure |
| Voucher effectiveness | 30% | Assumed probability that a voucher retains an at-risk customer |
| Retention period | 6 months | Assumed additional customer retention period |
| Profit margin | 25% | Assumed profit share of customer order value |
| Maximum vouchers | 1,000 | Maximum number affordable within the budget |

These values are planning assumptions rather than experimentally measured business outcomes. The results depend on their accuracy and should be reviewed with actual marketing and finance data before a real campaign.

#### 6.3 Expected customer value calculation

The Month 15 test dataset was joined with the customer-level churn predictions using `customer_id`. The join was validated as one-to-one, and the pipeline checked for missing predictions, missing required values and invalid churn probabilities.

The estimated monthly profit for each customer was calculated as:

`Monthly Profit = Order Value × Profit Margin`

The expected retained profit was calculated as:

`Expected Retained Profit = Churn Probability × Voucher Effectiveness × Retention Months × Monthly Profit`

The expected net value was then calculated as:

`Expected Net Value = Expected Retained Profit − Voucher Cost`

For this project, the calculation uses a 25% profit margin, 30% voucher effectiveness, six months of assumed retention and a ₹200 voucher cost.

A customer is considered eligible only when expected net value is greater than zero. Customers with zero or negative expected net value are excluded from voucher selection.

This calculation is a simplified expected-value framework. It assumes the voucher effectiveness and retention period are applicable to the selected customers. It does not include campaign administration costs, discount redemption behaviour, customer-level differences in voucher response or uncertainty around future order value.

#### 6.4 Voucher selection and budget control

After calculating expected net value, eligible customers are sorted in descending order. The customers with the highest expected net value are selected first.

The number of vouchers is limited by:

`Maximum Vouchers = Monthly Budget ÷ Voucher Cost`

With a ₹2,00,000 budget and a ₹200 voucher cost, the strategy can issue at most 1,000 vouchers.

The selection process is:

1. Calculate expected net value for every Month 15 customer.
2. Keep only customers with positive expected net value.
3. Sort eligible customers by expected net value, highest first.
4. Select up to 1,000 customers.
5. Calculate total voucher spending and remaining budget.
6. Validate that the selected customer IDs are unique and total spending does not exceed the budget.

The process produces three useful outputs:

| Output file | Purpose |
| --- | --- |
| `outputs/retention_decisions.csv` | Customer-level value calculations |
| `outputs/eligible_retention_customers.csv` | Customers with positive expected net value |
| `outputs/voucher_selection_details.csv` | Ranked selected customers and selection details |
| `outputs/voucher_list.csv` | Final customer ID list for voucher allocation |

The final voucher list contains customer IDs only, making it suitable as a simple campaign selection file.

#### 6.5 Month 15 voucher selection results

The strategy was applied to all 8,763 customers in the Month 15 test dataset.

| Measure | Result |
| --- | ---: |
| Customers analysed | 8,763 |
| Customers with positive expected net value | 1,258 |
| Customers selected | 1,000 |
| Customers not selected from eligible group | 258 |
| Voucher cost per customer | ₹200 |
| Total voucher spending | ₹2,00,000 |
| Remaining budget | ₹0 |
| Total expected net value of selected customers | ₹2,59,758.91 |

The strategy identified 1,258 customers with positive expected net value. Since the budget supports only 1,000 vouchers, the 1,000 highest-ranked eligible customers were selected.

The expected net value of ₹2,59,758.91 is the sum of the model-based expected net values for the selected customers under the stated assumptions. It is not guaranteed future profit or measured campaign revenue.

The final selection contains 1,000 unique customer IDs and uses the full available voucher budget.

#### 6.6 Sensitivity analysis

Voucher effectiveness is uncertain. To understand how this assumption affects the strategy, five scenarios were evaluated: 10%, 20%, 30%, 40% and 50% effectiveness.

For each scenario, expected retained profit and expected net value were recalculated. Customer eligibility and ranking were also recalculated rather than keeping the original eligible list fixed.

| Assumed Effectiveness | Eligible Customers | Selected Customers | Budget Used | Overlap with 30% Base List | Expected Net Value |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 198 | 198 | ₹39,600 | 19.80% | ₹17,807.41 |
| 20% | 709 | 709 | ₹1,41,800 | 70.90% | ₹1,13,277.63 |
| 30% | 1,258 | 1,000 | ₹2,00,000 | 100.00% | ₹2,59,758.91 |
| 40% | 1,801 | 1,000 | ₹2,00,000 | 100.00% | ₹4,13,011.87 |
| 50% | 2,322 | 1,000 | ₹2,00,000 | 100.00% | ₹5,66,264.84 |

At 10% effectiveness, only 198 customers have positive expected net value, so the entire budget is not required. At 20%, 709 customers qualify. At the base assumption of 30%, the number of eligible customers exceeds the budget capacity and the full 1,000 vouchers are allocated.

At higher assumed effectiveness levels, more customers become eligible, but the selection remains limited to 1,000 customers. The selected customer list has 100% overlap with the 30% base list in the 40% and 50% scenarios.

The analysis shows that the estimated financial outcome and the number of eligible customers are sensitive to the assumed voucher effectiveness. The 30% assumption should therefore be treated as a scenario for planning, not as a proven response rate.

#### 6.7 Historical Month 14 evaluation

A historical evaluation was performed using Month 14 customers, their actual next-month churn labels and out-of-sample churn probabilities from the churn model.

The evaluation followed the same expected-value calculation and voucher-selection rules used for Month 15. The historical test data contained 8,949 customers. The selected list was limited to 1,000 customers.

| Measure | Historical result |
| --- | ---: |
| Month 14 customers evaluated | 8,949 |
| Eligible customers | 1,003 |
| Selected customers | 1,000 |
| Actual churners among selected customers | 255 |
| Selected customer churn rate | 25.50% |
| Overall Month 14 churn rate | 8.94% |
| Estimated retained profit | ₹4,31,293.50 |
| Voucher spending | ₹2,00,000 |
| Estimated net value | ₹2,31,293.50 |

The selected group had a 25.50% actual churn rate, compared with an overall Month 14 churn rate of approximately 8.94%. This indicates that the ranking strategy concentrated customers with a higher observed churn rate than the overall customer population.

The estimated retained profit was calculated for selected customers who actually churned, using their monthly profit, the assumed 30% voucher effectiveness and the six-month retention assumption. Voucher spending was then subtracted to calculate estimated net value.

This is a retrospective scenario estimate. The actual churn labels show which selected customers churned, but they do not show whether those customers would have been retained if they had received a voucher.

#### 6.8 Comparison with random allocation

A random-allocation benchmark was created to assess whether ranking customers by expected net value provided a better estimated selection than choosing the same number of customers randomly.

The evaluation ran 500 random selection simulations. Each simulation selected 1,000 Month 14 customers and applied the same assumed voucher effectiveness, retention period, profit margin and voucher cost.

| Measure | Result |
| --- | ---: |
| Strategy estimated net value | ₹2,31,293.50 |
| Average random estimated net value | −₹1,00,151.36 |
| Estimated advantage over random | ₹3,31,444.86 |
| Number of random simulations | 500 |

Under the same assumptions, the ranked strategy produced a higher estimated net value than the average random selection.

This comparison supports the use of churn probability and customer value together when prioritizing retention spending. However, it remains a model-based historical comparison. It is not a controlled experiment and does not demonstrate the causal impact of vouchers.

#### 6.9 Business recommendations

The results suggest the following actions for the FreshBox marketing team:

- Prioritize customers with positive expected net value rather than selecting customers only by churn probability.
- Rank eligible customers by expected net value when the number of eligible customers exceeds the available voucher budget.
- Review the voucher effectiveness assumption using actual campaign response and redemption data.
- Track voucher redemption, repeat orders, customer retention and realized profit after each campaign.
- Compare voucher recipients with a suitable control group to estimate incremental retention.
- Recalculate customer eligibility and expected value when updated churn predictions and order values become available.

A controlled randomized voucher experiment would provide stronger evidence about actual voucher effectiveness. It could compare retention and profitability among randomly assigned voucher and no-voucher groups.

#### 6.10 Limitations

The Phase 5 strategy has several limitations:

- Voucher effectiveness of 30% is an assumption and has not been established through a randomized experiment.
- The six-month retention period is also an assumption.
- Monthly profit is estimated using order value and a fixed 25% margin.
- Customer behaviour and future order values may change after the prediction date.
- The historical evaluation estimates retained profit for actual churners under the assumed effectiveness; it does not measure actual voucher-driven retention.
- The random benchmark uses 500 simulations and provides a comparison under the same assumptions, not proof of causal impact.
- Campaign operating costs and other indirect costs are not included in the expected net value calculation.

These limitations should be considered before using the selection list for a real marketing campaign.

#### 6.11 Phase 5 outcome

Phase 5 delivers a reusable customer-value calculation, budget-constrained voucher selection, a sensitivity analysis, and a historical comparison against random allocation.

For Month 15, the strategy selected 1,000 customers from 1,258 eligible customers within the ₹2,00,000 budget. The expected net value under the base assumptions was ₹2,59,758.91.

The Month 14 historical evaluation showed a 25.50% churn rate among selected customers, compared with 8.94% overall, and a higher estimated net value than the average random-allocation benchmark.

The results provide a structured way to prioritize retention spending. Actual voucher effectiveness and incremental profit should be measured through a controlled campaign before treating the estimated returns as realized business outcomes.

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
