# FreshBox Customer Intelligence & Retention Strategy

**Author:** Vaidik Vala

An end-to-end machine learning project that helps FreshBox understand
customer behaviour, identify customers at risk of churning,
recommend retention vouchers, and forecast daily orders across cities.

## 1. Business Problem

FreshBox wants to improve customer retention, allocate marketing budgets effectively, and plan operations based on expected order demand.

This project addresses five business questions:

1. Who are our different types of customers?
2. Which customers are likely to churn?
3. Which customers should receive retention vouchers?
4. How many orders can each city expect?
5. How can business teams use these insights to make better decisions?

## 2. Project Features

- Customer data cleaning and quality checks.
- Customer segmentation using K-Means clustering.
- Churn prediction using machine learning.
- Daily city-level order forecasting.
- Budget-based customer retention and voucher selection.
- Interactive Streamlit dashboard.

## 3. Machine Learning Approach

### Phase 1 – Data Cleaning

Audited and cleaned five datasets:

- Customer information
- Monthly customer activity
- Historical churn labels
- Daily city orders
- Month 15 test features

Preserved missing values and created data-quality indicators where appropriate.

### Phase 2 – Customer Segmentation

Used K-Means clustering with RobustScaler.

Five customer personas were identified:

| Customer Segment | Customers | Share |
|---|---:|---:|
| Regular / Engaged | 10,416 | 52.48% |
| Low-Engagement | 6,103 | 30.75% |
| Service and Payment Problems | 2,025 | 10.20% |
| High-Value | 1,073 | 5.41% |
| Inactive / Non-Purchasing | 231 | 1.16% |

Average seed-to-seed Adjusted Rand Index: 0.9978.

### Phase 3 – Churn Prediction

Compared three models:

- Logistic Regression
- Random Forest
- HistGradientBoostingClassifier

Selected HistGradientBoostingClassifier.

Month 14 test performance:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8016 |
| PR-AUC | 0.3175 |
| Precision | 0.2970 |
| Recall | 0.4875 |
| F1-score | 0.3691 |
| Accuracy | 0.8510 |

The model was retrained on all historical labelled records to predict Month 15 churn risk.

Month 15 results:

- Customers analysed: 8,763
- Customers classified as At Risk: 1,306
- At-risk share: 14.9%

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

**Note:** The June 2026 forecast is historical project analysis, not a current future forecast.

### Phase 5 – Retention Strategy

Business assumptions:

| Parameter | Value |
|---|---:|
| Voucher cost | ₹200 |
| Monthly voucher budget | ₹2,00,000 |
| Assumed voucher effectiveness | 30% |
| Retention period | 6 months |
| Profit margin | 25% |
| Maximum vouchers | 1,000 |

Month 15 retention selection:

- Eligible customers: 1,258
- Selected customers: 1,000
- Budget used: ₹2,00,000
- Expected net value: ₹2,59,758.91

Historical Month 14 evaluation:

- Customers selected: 1,000
- Actual churners among selected customers: 255
- Selected customer churn rate: 25.50%
- Overall Month 14 churn rate: 8.94%
- Estimated net value: ₹2,31,293.50

These financial results are estimates based on assumed voucher effectiveness. They do not establish a causal voucher impact.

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

The raw datasets should be obtained from the approved dataset source.

## 7. Installation

Python 3.12 is the tested environment.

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

It regenerates the processed datasets, model files, and output CSVs.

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
- Unusual customer-value records should be reviewed before making financial decisions.

## 12. Conclusion

FreshBox Customer Intelligence combines customer segmentation, churn prediction, demand forecasting, and retention optimization in one reproducible machine learning project.

The Streamlit application makes the results accessible to marketing and business teams, helping them explore customer risk, review retention recommendations, and understand city-level demand.


---

## April 2026 Follow-up (Month 16)

A separate follow-up notebook extends the original capstone. The original notebook and its historical results are preserved.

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

Confirmed Hyderabad order and discount values for months 10, 11 and 12 that were stored in paise were converted to rupees by dividing by 100. Original values were retained in audit columns.

- Confirmed records corrected: 2,899
- Monthly activity records after cleaning: 153,346
- Negative order values after correction: 0
- Negative discount values after correction: 0
- Discounts greater than order values: 0
- Maximum corrected order value: ₹12,300
- Average clustering ARI across tested seeds: 0.9973

### Follow-up files

- `notebooks/freshbox-followup-april-2026(15).ipynb`
- `outputs/viva_predictions.csv`
- `outputs/viva_voucher_list.csv` — 25% margin comparison
- `outputs/viva_voucher_list_20_percent.csv` — updated 20% margin list
- `task_notes.md`
- `reports/FreshBox_Final_Fix_Report.md`

The follow-up notebook is a separate analysis workflow and must be run independently with its required follow-up input data.