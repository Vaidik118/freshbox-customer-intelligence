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

#### Latest corrected persona distribution

| Customer Segment | Customers | Share |
|---|---:|---:|
| Regular / Engaged | 8,671 | 43.69% |
| Low-Engagement | 5,809 | 29.27% |
| Payment & Support Problems | 1,890 | 9.52% |
| Delivery & Support Problems | 3,247 | 16.36% |
| Inactive / Non-Purchasing | 231 | 1.16% |
| **Total** | **19,848** | **100.00%** |

The labels are assigned from cluster behaviour. The corrected monetary values changed the cluster profiles, so the current personas and counts differ from the original pre-correction analysis.

#### Churn rate by persona

| Customer Segment | Month 14 churn rate |
|---|---:|
| Payment & Support Problems | 18.89% |
| Delivery & Support Problems | 18.65% |
| Low-Engagement | 10.37% |
| Inactive / Non-Purchasing | 9.63% |
| Regular / Engaged | 6.21% |

Average seed-to-seed Adjusted Rand Index (ARI): **0.9973**.

The K-Means experiments evaluated K=2 through K=10. K=4 had a higher sampled silhouette score (0.2410) than K=5 (0.2061). K=5 was retained to support the five-persona business interpretation; the silhouette result indicates that cluster separation is modest and personas should be interpreted alongside their behavioural profiles.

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

#### Latest Month 14 test performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8008 |
| PR-AUC | 0.3137 |
| Precision | 0.2955 |
| Recall | 0.4850 |
| F1-score | 0.3673 |
| Accuracy | 0.8506 |

The final model was retrained on all historical labelled records to predict Month 15 churn risk.

#### Month 15 scoring

- Customers scored: 8,763
- Customers classified as At Risk: 1,320
- At-risk share: 15.06%
- Average predicted churn probability: 7.97%

### Phase 4 – Order Forecasting

Developed a Random Forest model using:

- Historical order lags
- Rolling averages
- Calendar features
- City information

Validation period: May 4–31, 2026.

| Model | MAE | WAPE |
|---|---:|---:|
| Random Forest | 10.74 | 17.16% |
| Seasonal Naive | 14.01 | 22.39% |

Generated 336 city-date predictions for June 1–28, 2026, covering 12 cities.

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

## 9. Run the Streamlit Application

After the pipeline completes, run:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 10. Technologies Used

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

## 11. Limitations and Assumptions

- Churn predictions are probabilistic estimates, not certain outcomes.
- Voucher effectiveness is assumed to be 30%; it has not been established through a randomized experiment.
- Historical retention results do not prove causal voucher impact.
- Forecast results represent the specified historical validation and forecast periods.
- Some Month 15 customers do not have a matching historical segmentation record.
- K-Means stability across random seeds does not mean that all clusters are strongly separated; the K=5 silhouette score was 0.2061.
- Unusual customer-value records should be reviewed before making financial decisions.

## 12. Conclusion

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
