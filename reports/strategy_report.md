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

#### 2.4 Customer Profile and Business Insights

The customer dataset also provides useful descriptive insights:

- Customers aged 25–44 account for 13,581 records, approximately 66.4% of the customer base.
- Mumbai (3,303), Delhi (3,026) and Bengaluru (2,883) have the largest customer counts.
- Instagram (5,766) and Google (5,326) are the leading acquisition channels.
- The 3 Meals plan is the most common plan, with 8,989 customers.

These findings can help marketing prioritise communication for the largest age groups, review acquisition-channel performance and plan campaigns around popular subscription choices. They describe the available customer data and do not establish that any channel or customer characteristic causes higher retention or revenue.

#### 2.5 Issues Log and Business Impact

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

#### 3.1 Objective and feature preparation

The objective was to create a small number of behaviour-based customer personas that marketing can use for targeted engagement and retention.

Monthly activity was aggregated by customer into nine features: active months, average orders, average order value, skipped weeks, rating, support tickets, delivery delays, payment failures and app sessions. These features were joined with customer profiles. The inner join produced 19,848 customers; 599 profiles had no historical monthly activity.

Customer-level rating and delivery-delay missing indicators were retained. Missing ratings were imputed with the median of 3.5625 and missing delivery delays with approximately 0.1429. Average order value was transformed with `log1p`, and RobustScaler was applied to reduce the influence of extreme values.

#### 3.2 Cluster-count experiments and selection

K-Means was evaluated for K=2 to K=10 using `random_state=42`, `n_init=10` and a 3,000-record silhouette sample.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 98,942.61 | 0.2384 |
| 3 | 84,424.77 | 0.2275 |
| 4 | 71,048.03 | 0.2410 |
| 5 | 64,215.32 | 0.2061 |
| 6 | 59,865.89 | 0.1508 |
| 7 | 56,616.96 | 0.1517 |
| 8 | 54,023.63 | 0.1455 |
| 9 | 51,674.77 | 0.1451 |
| 10 | 49,757.21 | 0.1454 |

K=4 had the highest sampled silhouette score among the tested values (0.2410). K=5 scored 0.2061, while K=2 scored 0.2384. Inertia decreased as K increased, as expected, and was not used alone to choose the final solution. K=5 was retained for the requested five-persona business interpretation, not because it had the highest silhouette score. The K=5 score indicates modest cluster separation, so the personas should be treated as practical behavioural groupings rather than perfectly distinct customer types.

#### 3.3 Personas and marketing actions

The final model assigned 19,848 customers to five personas. Cluster numbers are technical labels; names were assigned after reviewing the behavioural profiles.

| Persona | Customers (share) | Key characteristics | Month 14 churn | Suggested action |
|---|---:|---|---:|---|
| Regular / Engaged | 8,671 (43.69%) | 9.74 active months, 2.99 orders, 8.79 app sessions | 18.89% | Loyalty rewards and referrals |
| Low-Engagement | 5,809 (29.27%) | 6.69 active months, 1.69 orders, 1.91 skipped weeks | 6.21% | Personalised engagement campaigns |
| Payment & Support Problems | 1,890 (9.52%) | 0.44 average payment failures and 0.49 support tickets | 9.63% | Improve payment reliability and support |
| Delivery & Support Problems | 3,247 (16.36%) | 0.52 average delivery delays and 0.47 support tickets | 18.65% | Delivery reliability and service recovery |
| Inactive / Non-Purchasing | 231 (1.16%) | 1.48 active months and zero average orders | 10.37% | Re-engagement campaigns |

The Month 14 churn analysis covered 8,949 unique customers, all matched to a persona. Regular / Engaged had the highest observed churn rate (18.89%), followed closely by Delivery & Support Problems (18.65%). These historical rates describe groups; they are not individual future churn probabilities or evidence of causation. The unexpectedly high rate in the Regular / Engaged group should be interpreted with the cluster profile and investigated before targeted campaigns are designed.

The old High-Value label was removed after the paise correction and profile review: that cluster was characterised by elevated delivery delays, not high order value. The corrected five-persona output reports rupee-denominated order values.

#### 3.4 Stability and coverage

The K=5 solution was rerun with seeds 21, 42, 100, 123 and 2026, each using `n_init=10`. Adjusted Rand Index comparisons against seed 21 were 0.9992, 0.9975, 0.9970 and 0.9955, giving an average ARI of 0.9973. This indicates consistency across initialisation settings on the same dataset; it does not prove stability on new customer samples.

Of 8,763 Month 15 customers, 8,164 (93.16%) had a historical persona. The remaining 599 (6.84%) had no historical monthly activity and therefore could not be assigned a behaviour-based cluster. No artificial personas were created. The app displays **No historical persona** for these customers while retaining their churn and voucher results.

**Phase 2 outcome:** Five actionable personas were created and exported with cluster profiles, historical churn rates and marketing recommendations. The solution includes cluster-count evidence, an initialisation stability check and explicit coverage and outlier limitations.

### 4. Phase 3 – Churn Prediction

#### 4.1 Objective and data preparation

The objective was to predict the probability that an active customer would cancel during the following calendar month. The modelling dataset contained 118,670 customer-month records, with an overall churn rate of 8.26%.

A time-based split was used to simulate future prediction:

| Dataset | Snapshot months | Records |
|---|---|---:|
| Training | 3–11 | 91,190 |
| Validation | 12–13 | 18,531 |
| Historical holdout | 14 | 8,949 |

Ten historical activity features were used: orders, order value, discount used, skipped weeks, average rating, support tickets, delivery delays, payment failures, app sessions and a missing-rating indicator. Missing ratings were imputed using the training median of 3.7. The historical holdout was kept separate from training and validation.

#### 4.2 Model comparison and evaluation

Because churn represented only 8.26% of labelled records, accuracy alone could hide poor identification of churners. PR-AUC was selected as the primary comparison metric because it evaluates precision and recall for the minority churn class. ROC-AUC was used as a complementary ranking metric.

Three models were compared on validation data:

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.15 | 0.7972 | 0.3083 | 0.2622 | 0.4756 | 0.3380 |
| Logistic Regression | 0.65 | 0.7929 | 0.2937 | 0.2505 | 0.5069 | 0.3353 |
| Random Forest | 0.30 | 0.7453 | 0.2189 | 0.1597 | 0.7459 | 0.2631 |

HistGradientBoostingClassifier (reported as Gradient Boosting) was selected because it achieved the highest validation PR-AUC and slightly highest F1-score. Random Forest had higher recall but substantially lower precision, generating more false alerts.

#### 4.3 At-risk threshold

The original notebook tested Gradient Boosting thresholds from 0.10 to 0.90 in steps of 0.05. Selected results were:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.10 | 0.2026 | 0.6990 | 0.3141 |
| 0.15 | 0.2614 | 0.4787 | 0.3382 |
| 0.20 | 0.3291 | 0.3392 | 0.3341 |
| 0.25 | 0.4059 | 0.2416 | 0.3029 |
| 0.30 | 0.4583 | 0.1790 | 0.2574 |

The 0.15 threshold produced the highest F1-score among the tested values and was selected as the operating rule:

- Probability ≥ 0.15: **At Risk**
- Probability < 0.15: **Not At Risk**

The original notebook reported validation F1 of 0.3382; the current reusable pipeline produced 0.3380. The small difference is documented rather than treated as identical. The threshold balances identifying churners with limiting false alerts; it is not a cost-optimised business threshold.

#### 4.4 Month 14 holdout performance

The selected model was evaluated on the separate Month 14 holdout:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8016 |
| PR-AUC | 0.3175 |
| Precision | 0.2970 |
| Recall | 0.4875 |
| F1-score | 0.3691 |
| Accuracy | 0.8510 |

The confusion matrix contained 7,226 true negatives, 923 false positives, 410 false negatives and 390 true positives. The model identified 390 of 800 actual churners. The false alerts and missed churners show why risk scores should support marketing prioritisation rather than automatic decisions.

#### 4.5 Churn drivers and model errors

Permutation importance on validation data identified app sessions (0.1433) and average rating (0.1237) as the strongest predictive features. Other values were delivery delays (0.0217), order value (0.0205), skipped weeks (0.0148), payment failures (0.0136), discount used (0.0109), orders (0.0102), support tickets (0.0051) and missing-rating flag (0.0048).

These are global measures of model reliance, not causal effects or individual explanations.

The Month 14 error analysis recorded 7,616 correct predictions, 923 false positives and 410 false negatives. Median app sessions were 7 for correct predictions, 2 for false positives and 4 for false negatives. False positives also had two median skipped weeks, compared with one in the other groups. These patterns suggest that low engagement can generate false alerts, while some customers churn despite moderate app activity. The available features cannot capture every reason for cancellation.

#### 4.6 Month 15 predictions and limitations

After evaluation, the selected model was retrained on all 118,670 labelled records and scored all 8,763 Month 15 customers.

| Month 15 result | Customers |
|---|---:|
| Total scored | 8,763 |
| At Risk | 1,306 |
| Not At Risk | 7,457 |
| At-risk share | 14.9% |

The mean predicted churn probability was 0.0797. The required `churn_test.csv` contains exactly `customer_id` and `churn_probability`, with one prediction per test customer.

Month 15 labels are hidden and unavailable locally, so its true predictive performance cannot yet be calculated. The Month 14 results are historical holdout performance, not the hidden Month 15 score. Other limitations include unobserved reasons for cancellation, false alerts, and the fact that permutation importance does not prove causation.

**Phase 3 outcome:** The project delivers reusable churn modelling code, model comparisons, a validation-based at-risk rule, driver and error analysis, Month 15 predictions and the required submission CSV. Gradient Boosting achieved the highest validation PR-AUC among the three tested models.


### 5. Phase 4 – Daily City Order Forecasting

#### 5.1 Objective and data split

The objective was to forecast daily orders for 12 cities to support staffing, inventory, delivery capacity and demand planning.

The source dataset covered January 1, 2025, to May 31, 2026. After data preparation and feature generation, 5,822 model-ready records remained. A chronological split was used to evaluate the model on later dates rather than randomly selected observations.

| Dataset | Period | Records |
|---|---|---:|
| Training | Through May 3, 2026 | 5,486 |
| Validation | May 4–31, 2026 | 336 |

The validation period contained 28 dates for each of the 12 cities.

#### 5.2 Features and model selection

The global forecasting model used the following feature groups:

| Feature group | Features |
|---|---|
| Lag | Previous 1, 7, 14 and 28 days |
| Rolling | 7-day and 28-day averages |
| Calendar | Weekday, day, month, weekend and week of year |
| City | City indicator features |

A global Random Forest Regressor was trained across all cities, using 300 trees, `min_samples_leaf=3` and `random_state=42`. A seasonal-naive forecast was used as the baseline.

| Model | Validation MAE (orders) | WAPE |
|---|---:|---:|
| Random Forest | 10.74 | 17.16% |
| Seasonal Naive | 14.01 | 22.39% |

MAE measures average absolute error in orders; WAPE measures total absolute error relative to total actual demand. Random Forest improved MAE by approximately 23.34% and WAPE by 23.36% compared with the baseline. It was selected because it performed better on both validation metrics. This result does not guarantee the same improvement in every future period.

#### 5.3 City-level validation performance

| City | MAE (orders) | WAPE |
|---|---:|---:|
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

Chennai and Delhi had the lowest WAPE, while Kochi and Lucknow had the highest. Mumbai had the highest MAE, at 20.05 orders, but its WAPE was 15.95%. This illustrates why both absolute and percentage errors are useful: cities with larger order volumes can have higher absolute errors without having the highest relative errors. Kochi and Lucknow need closer monitoring.

#### 5.4 Residual analysis

A record-level comparison of all 336 validation predictions showed mean actual demand of 62.60 orders and mean predicted demand of 65.72. The average signed error was +3.12 orders. The model overpredicted 212 records and underpredicted 124.

Mumbai had a positive mean bias of 13.77 orders, while Bengaluru had a negative bias of 4.56. Delhi's bias was +5.64 and Chennai's was close to zero. Sunday and Monday had higher MAE values (14.66 and 14.51) than Friday (7.34).

Large individual errors included approximately +75 orders in Mumbai on May 10, -62 in Hyderabad on May 31 and -60 in Bengaluru on May 11. These results indicate that the model does not capture every sudden demand change.

Possible limitations include the absence of promotion, public-holiday and active-subscriber features, even though these fields are available in the source data. Recursive forecasting can also carry earlier errors into later predictions. These are possible explanations, not confirmed causes. Future experiments should test these features and additional validation periods.

#### 5.5 June forecast and business use

The pipeline generated predictions for June 1–28, 2026, for all 12 cities. The required file is `outputs/orders_forecast.csv`, with columns `date`, `city` and `predicted_orders`.

| Output check | Result |
|---|---:|
| Forecast rows | 336 |
| Cities | 12 |
| Dates | 28 |
| First date | June 1, 2026 |
| Last date | June 28, 2026 |
| Missing values | 0 |
| Duplicate date-city combinations | 0 |

The total predicted demand was approximately 20,764.94 orders across all cities and dates. This is a model estimate, not an observed actual total. The output supports the Streamlit forecast page and can help inform staffing, inventory preparation, delivery capacity and city-level demand monitoring.

The forecasts should be treated as planning estimates rather than fixed targets. Promotions, holidays, weather, service disruptions and local events may change actual demand. The June 2026 output is a historical project deliverable, not a forecast for an upcoming month.

#### 5.6 Limitations and outcome

The historical dataset covers a limited period and may not capture every seasonal pattern or unexpected event. Validation errors vary across cities, particularly for Kochi and Lucknow. Accuracy should be monitored by comparing forecasts with actual orders as new data becomes available. Future work could add promotion and holiday features, test other forecasting algorithms, use longer validation windows and retrain regularly.

**Phase 4 outcome:** A reusable forecasting script, model-versus-baseline comparison, city-level error analysis and a validated 336-row June forecast were delivered. Random Forest achieved MAE of 10.74 orders and WAPE of 17.16%, outperforming the seasonal-naive baseline on the validation period.


### 6. Phase 5 – Retention Strategy and Voucher Optimization

#### 6.1 Objective and business assumptions

The objective was to select Month 15 customers for ₹200 retention vouchers while maximizing estimated net value within the ₹2,00,000 monthly budget.

The decision combines predicted churn probability, estimated customer profit and assumed voucher effectiveness.

| Business assumption | Value |
|---|---:|
| Voucher cost | ₹200 |
| Monthly budget | ₹2,00,000 |
| Voucher effectiveness | 30% |
| Additional retention period | 6 months |
| Profit margin | 25% |
| Maximum vouchers | 1,000 |

These are planning estimates, not experimentally confirmed outcomes.

#### 6.2 Expected-value calculation and selection rule

Monthly profit is estimated as:

`Monthly Profit = Order Value × 25%`

Expected retained profit is:

`Expected Retained Profit = Churn Probability × 30% × 6 × Monthly Profit`

Expected net value is:

`Expected Net Value = Expected Retained Profit − ₹200`

Customers with positive expected net value are eligible. Eligible customers are ranked from highest to lowest expected net value, and up to 1,000 are selected. This ensures that voucher expenditure does not exceed the available budget.

The Month 15 customer and prediction datasets were joined using customer ID. The pipeline validates customer uniqueness, missing values and churn probabilities. It exports customer-level decisions, eligible customers, selection details and the final `voucher_list.csv`.

#### 6.3 Month 15 selection results

The strategy was applied to all 8,763 Month 15 customers.

| Measure | Result |
|---|---:|
| Customers analysed | 8,763 |
| Eligible customers | 1,258 |
| Selected customers | 1,000 |
| Eligible but not selected | 258 |
| Voucher spending | ₹2,00,000 |
| Remaining budget | ₹0 |
| Expected net value | ₹2,59,758.91 |

The 1,000 selected customers had the highest positive expected net values among eligible customers. The ₹2,59,758.91 is a scenario-based estimate under the business assumptions, not guaranteed or realized profit.

#### 6.4 Sensitivity analysis

Voucher effectiveness is uncertain, so the eligibility and selection calculations were repeated at five assumed effectiveness levels. Eligibility and customer rankings were recalculated for each scenario.

| Effectiveness | Eligible | Selected | Budget Used | Expected Net Value |
|---:|---:|---:|---:|---:|
| 10% | 198 | 198 | ₹39,600 | ₹17,807.41 |
| 20% | 709 | 709 | ₹1,41,800 | ₹1,13,277.63 |
| 30% | 1,258 | 1,000 | ₹2,00,000 | ₹2,59,758.91 |
| 40% | 1,801 | 1,000 | ₹2,00,000 | ₹4,13,011.87 |
| 50% | 2,322 | 1,000 | ₹2,00,000 | ₹5,66,264.84 |

At 10% and 20% effectiveness, fewer than 1,000 customers qualify, so the full budget is not used. At 30% and above, the budget limit restricts selection to 1,000 customers. The selected list overlaps the 30% base list by 19.8% at 10%, 70.9% at 20%, and 100% at both 40% and 50%.

The results show that eligibility and estimated financial returns are sensitive to voucher effectiveness. The 30% assumption should be treated as a planning scenario until actual campaign evidence is available.

#### 6.5 Historical Month 14 evaluation

The selection method was evaluated using 8,949 Month 14 customers, their actual next-month churn labels and out-of-sample churn probabilities.

| Measure | Result |
|---|---:|
| Eligible customers | 1,003 |
| Selected customers | 1,000 |
| Actual churners among selected | 255 |
| Selected-group churn rate | 25.50% |
| Overall Month 14 churn rate | 8.94% |
| Estimated retained profit | ₹4,31,293.50 |
| Voucher spending | ₹2,00,000 |
| Estimated net value | ₹2,31,293.50 |

The selected group had a higher observed churn rate than the overall Month 14 population. Estimated retained profit was calculated for selected customers who actually churned, using the assumed voucher effectiveness, retention period and profit margin.

This is a retrospective scenario estimate. Actual churn labels cannot establish whether a voucher would have prevented cancellation.

#### 6.6 Comparison with random allocation

The ranked strategy was compared with 500 random selections of 1,000 Month 14 customers. The same business assumptions and value calculation were applied to every simulation.

| Measure | Estimated Net Value |
|---|---:|
| Ranked strategy | ₹2,31,293.50 |
| Average random selection | -₹1,00,151.36 |
| Estimated advantage | ₹3,31,444.86 |

The comparison supports ranking customers using churn risk and estimated value rather than selecting them randomly. However, this historical simulation is not a controlled experiment and does not prove that vouchers cause retention.

#### 6.7 Business recommendations, confidence and limitations

Marketing should prioritize customers with positive expected net value and use the ranking when eligible customers exceed the available budget. Campaigns should track voucher redemption, repeat orders, retention and realized contribution profit.

**Confidence assessment:** Confidence is moderate in the ranking as a customer-prioritisation method, based on the historical comparison and sensitivity analysis. Confidence is low in the exact financial return because voucher effectiveness and additional retention duration have not been experimentally verified.

Other limitations include the assumed 30% effectiveness, six-month retention period and fixed 25% profit margin. Future order values may change, and campaign administration costs are excluded.

A randomized treatment-and-control voucher pilot is recommended to measure incremental retention and profitability before scaling the strategy.

**Phase 5 outcome:** A reusable expected-value calculation, budget-constrained voucher list, five-scenario sensitivity analysis, historical evaluation and random-allocation comparison were delivered. Month 15 selection contains 1,000 unique customers within the ₹2,00,000 budget, with an estimated net value of ₹2,59,758.91 under the stated assumptions.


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
