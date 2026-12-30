# FreshBox Customer Intelligence & Retention Strategy

**Author:** Vaidik Vala

An end-to-end machine learning project that helps FreshBox understand customer behaviour, identify customers at risk of churning, recommend retention vouchers, and forecast daily orders across cities.

## 1. Business Problem

FreshBox wants to improve customer retention, allocate marketing budgets effectively, and plan operations based on expected order demand.

This project addresses five business questions:

1. Who are our different types of customers?
2. Which customers are likely to churn?
3. Which customers should receive retention vouchers?
4. How many orders can each city expect?
5. How can business teams use these insights to make better decisions?

## 2. Project Features

- Customer data cleaning and data-quality checks.
- Hyderabad monetary-unit correction with original-value audit columns.
- Customer segmentation using K-Means clustering.
- Churn prediction using machine learning.
- Daily city-level order forecasting.
- Budget-based customer retention and voucher selection.
- Interactive Streamlit dashboard.

## 3. Machine Learning Approach

### Phase 1 – Data Cleaning

The pipeline audits and processes five datasets:

- Customer information
- Monthly customer activity
- Historical churn labels
- Daily city orders
- Month 15 test features

Key results from the latest complete pipeline run:

| Data-quality check | Result |
|---|---:|
| Customer records | 20,447 |
| Monthly activity rows before cleaning | 153,656 |
| Monthly activity rows after duplicate removal | 153,346 |
| Exact duplicate monthly rows removed | 310 |
| Hyderabad records corrected from paise to rupees | 2,899 |
| Daily city-order rows after cleaning | 6,192 |
| Cities covered | 12 |
| Month 15 customer records | 8,763 |

#### Hyderabad monetary correction

The investigation identified two confirmed groups of Hyderabad customer-month records in months 10–12 (October–December 2025) whose order and discount amounts were stored in paise rather than rupees:

- Group 1: 2,634 records.
- Group 2: 265 records.
- Total: 2,899 records.

Both `order_value_inr` and `discount_used_inr` are divided by 100 for those confirmed records. Original values are preserved in `order_value_original` and `discount_original`, and `hyderabad_paise_correction_flag` identifies corrected rows.

The correction runs before IQR outlier analysis and customer-level feature aggregation. The pipeline validates the selected groups and stops if the audited counts do not match.

### Phase 2 – Customer Segmentation

Used K-Means clustering with RobustScaler and nine customer-behaviour features.

Five personas are assigned from the observed cluster profiles. Persona counts and percentages are calculated from the current cluster assignments rather than fixed historical values.

#### Persona distribution and reproducibility

Persona names are assigned dynamically from the current K=5 cluster behavioural profiles. The repository does not hard-code historical customer counts or cluster IDs. This avoids publishing a stale distribution when the input data or clustering output changes.

After running the pipeline, use these generated files as the source of truth:

- `outputs/customer_personas.csv` — current persona counts, shares, business actions, and Month 14 churn rates.
- `outputs/customer_persona_sheet.csv` — persona-level behavioural profile.
- `outputs/customer_segments_final.csv` — customer-level persona assignment.
- `outputs/segment_profile.csv` — average feature values by persona.

The labels are descriptive interpretations of cluster profiles, not ground-truth customer classes.

The K-Means experiments evaluate K=2 through K=10. K=5 is retained for the five-persona business interpretation, although the sampled silhouette score must be considered alongside the K=4 result and other cluster-quality metrics. The stability check compares assignments across random seeds using ARI; high ARI means the assignments are reproducible, not that the clusters are well separated. Silhouette, Davies–Bouldin, and Calinski–Harabasz scores are exported separately in `outputs/kmeans_quality_k5.csv`.

### Phase 3 – Churn Prediction

Compared three classifiers:

- Logistic Regression
- Random Forest
- HistGradientBoostingClassifier (shown as “Gradient Boosting” in the pipeline comparison output)

Selected HistGradientBoostingClassifier based on validation PR-AUC.

The data was split chronologically:

| Split | Records |
|---|---:|
| Training | 91,190 |
| Validation | 18,531 |
| Month 14 test | 8,949 |

#### Probability calibration and Month 14 evaluation

The selected HistGradientBoosting model is calibrated with sigmoid (Platt) scaling using Month 12 only. The operating threshold is selected using Month 13 only. Month 14 is held out for final evaluation. The same calibrated estimator and selected threshold are then used to score Month 15, preserving the probability scale.

The pipeline writes the measured results to:

- `outputs/churn_calibration_metrics.csv` — raw versus calibrated Brier score, ROC-AUC, PR-AUC, and calibrated classification metrics.
- `outputs/churn_calibration_bins.csv` — predicted probability versus observed churn frequency by bin.
- `outputs/churn_error_analysis.csv` — Month 14 calibrated predictions and errors.

A lower Brier score is better. Calibration is considered beneficial only if the measured Month 14 calibrated Brier score is lower than the raw score; the existence of a calibration step alone does not prove improvement.

#### Month 15 scoring

The current scored-customer count, at-risk count, threshold, and average calibrated probability are written to the generated prediction outputs by the pipeline. Use those outputs for current values rather than copying numbers from an earlier run.

### Phase 4 – Order Forecasting

Compared two Random Forest feature sets against a seasonal-naive benchmark:

- Baseline: city, calendar features, order lags (1, 7, 14, 28 days), and rolling means (7 and 28 days).
- Enriched: baseline features plus lagged active subscribers, promotion indicator, and public-holiday indicator.
- Validation period: May 4–31, 2026.
- Selection: lowest validation WAPE among the two ML candidates; seasonal naive is retained as a benchmark.

Measured validation metrics and selected-model details are written to `outputs/forecast_validation_metrics.csv` and `outputs/forecast_model_selection.csv`. The selected model's city-level metrics are in `outputs/forecast_city_metrics.csv`. Do not reuse metrics from older runs as current results.

The June 1–28, 2026 forecast is generated in `outputs/orders_forecast.csv` for the 12 cities. No future promotion or holiday schedule is supplied in the current run, so those flags default to zero. Active subscribers are carried forward from the latest known value. This is an explicit assumption, not a future subscriber forecast.

**Note:** The June 2026 forecast is a historical project output, not a current future forecast.

### Phase 5 – Retention Strategy

The retention workflow uses churn probability and business assumptions to estimate expected retention value and select voucher recipients within the budget.

Business assumptions:

| Parameter | Value |
|---|---:|
| Voucher cost | ₹200 |
| Voucher budget | ₹2,00,000 |
| Assumed voucher effectiveness | 30% |
| Retention period | 6 months |
| Profit margin | 25% |
| Maximum vouchers | 1,000 |

#### Latest Month 15 voucher selection

| Metric | Result |
|---|---:|
| Eligible customers | 1,259 |
| Selected customers | 1,000 |
| Voucher spending | ₹2,00,000 |
| Remaining budget | ₹0 |
| Modelled expected net value at 30% effectiveness | ₹2,66,583.60 |

#### Historical Month 14 retention evaluation

| Metric | Result |
|---|---:|
| Customers evaluated | 8,949 |
| Eligible customers | 969 |
| Selected customers | 969 |
| Actual churners among selected customers | 248 |
| Selected-customer churn rate | 25.59% |
| Overall Month 14 churn rate | 8.94% |
| Estimated retained profit | ₹4,19,882.40 |
| Voucher spending | ₹1,93,800 |
| Estimated net value | ₹2,26,082.40 |
| Average random-selection net value | -₹97,068.30 |

These financial results are estimates based on assumed voucher effectiveness. The comparison with random selection is a historical model-based evaluation; it does not establish a causal voucher impact.

## 4. Streamlit Application

The application contains two pages.

### Customer Intelligence

Marketing users can enter a customer ID and view:

- Customer profile
- Customer persona, when available
- Churn probability and risk status
- Voucher selection decision
- Expected net value
- Potential customer risk signals

The displayed risk signals are rule-based indicators, not individual SHAP explanations.

### City Order Forecast

Users can:

- Select a city
- View daily predicted orders
- Explore forecast charts
- Check city-level validation accuracy
- Download the selected city's forecast CSV

## 5. Project Structure

```text
freshbox_phase6/
│
├── app/
│   ├── app.py
│   └── pages/
│       └── 1_City_Order_Forecast.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│
├── notebooks/
│   └── freshbox_ml_capstone.ipynb
│
├── reports/
│
├── src/
│   ├── data_cleaning.py
│   ├── segmentation.py
│   ├── churn_prediction.py
│   ├── forecasting.py
│   └── retention.py
│
├── tests/
│
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## 6. Dataset Requirements

Place these five CSV files inside `data/raw/`:

- `customers.csv`
- `monthly_activity.csv`
- `labels_train.csv`
- `daily_city_orders.csv`
- `test_features.csv`

The raw datasets should be obtained from the approved dataset source. Do not redistribute customer-level data publicly unless the data owner has explicitly permitted it.

## 7. Installation

Python 3.12 is the project's documented environment.

Clone the repository:

```bash
git clone https://github.com/Vaidik118/freshbox-customer-intelligence.git
cd freshbox-customer-intelligence
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Rebuild the Complete Project

After placing the five raw CSV files inside `data/raw/`, run:

```bash
python run_pipeline.py
```

This single command executes all five phases:

1. Data cleaning
2. Customer segmentation
3. Churn prediction
4. Order forecasting
5. Retention and voucher selection

It regenerates the processed datasets, model files, and output CSVs. The Hyderabad paise correction is part of the monthly cleaning step and is applied before segmentation.

## 9. Run automated tests\n\nRun the unit tests from the repository root:\n\n```bash\npytest -q\n```\n\nGitHub Actions runs the same test suite on pushes and pull requests using Python 3.12. The tests cover data-cleaning safeguards, clustering metrics, churn threshold/calibration helpers, forecast feature logic, and voucher budget selection.\n\n## 10. Run the Streamlit Application

After the pipeline completes, run:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 11. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Joblib
- Streamlit
- Plotly
- Matplotlib
- Seaborn

See `requirements.txt` for pinned package versions.

## 12. Limitations and Assumptions

- Churn predictions are probabilistic estimates, not certain outcomes.
- Voucher effectiveness is assumed to be 30%; it has not been established through a randomized experiment.
- Historical retention results do not prove causal voucher impact.
- Forecast results represent the specified historical validation and forecast periods.
- Some Month 15 customers do not have a matching historical segmentation record.
- K-Means stability across random seeds measures reproducibility, not cluster separation. Review the latest silhouette, Davies–Bouldin, and Calinski–Harabasz metrics together with the behavioural profiles.\n- Probability calibration is evaluated on the held-out Month 14 period; calibration should not be described as an improvement unless its Brier score is lower than the raw model's score.\n- Forecast business covariates must be genuinely known when a forecast is issued. The current June forecast uses documented defaults for promotions and holidays and carries forward the latest subscriber count.
- Unusual customer-value records should be reviewed before making financial decisions.

## 13. Conclusion

FreshBox Customer Intelligence combines customer segmentation, churn prediction, demand forecasting, and retention optimization in one reproducible machine learning project.

The Streamlit application makes the results accessible to marketing and business teams, helping them explore customer risk, review retention recommendations, and understand city-level demand.

---

## April 2026 Follow-up (Month 16)

A separate follow-up notebook extends the original capstone. It is a separate analysis workflow and is not run by `run_pipeline.py`. Its outputs should be interpreted independently from the latest five-phase pipeline results above.

### Customer scoring

| Item | Result |
|---|---:|
| Customers scored | 7,970 |
| Selected model | HistGradientBoosting baseline |
| Risk threshold | 0.17 |
| Customers classified as At Risk | 988 |
| At-risk share | 12.40% |

### Voucher scenarios

Both scenarios use a ₹200 voucher cost, 30% assumed voucher effectiveness, a 6-month retention period, and a ₹2,00,000 budget.

| Metric | 25% profit margin | 20% profit margin |
|---|---:|---:|
| Eligible / selected customers | 921 | 652 |
| Voucher spending | ₹1,84,200 | ₹1,30,400 |
| Remaining budget | ₹15,800 | ₹69,600 |

The 20% margin list is the updated follow-up output. The 25% list is retained for comparison. Voucher effectiveness is an assumption; these estimates do not prove causal voucher impact.

### Hyderabad monetary correction

The same confirmed Hyderabad monetary issue was investigated in the follow-up workflow:

- Confirmed records corrected: 2,899
- Monthly activity records after cleaning: 153,346
- Negative order values after correction: 0
- Negative discount values after correction: 0
- Discounts greater than order values: 0
- Average clustering ARI across tested seeds: 0.9973

### Follow-up files

- `notebooks/freshbox-followup-april-2026(15).ipynb`
- `outputs/viva_predictions.csv`
- `outputs/viva_voucher_list.csv` — 25% margin comparison
- `outputs/viva_voucher_list_20_percent.csv` — updated 20% margin list
- `task_notes.md`
- `reports/FreshBox_Final_Fix_Report.md`
