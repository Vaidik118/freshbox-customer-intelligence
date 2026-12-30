# FreshBox - April 2026 Follow-up Task

## Task 1 - Score April 2026 customers

- Prediction month: April 2026 (Month 16)
- Customers scored: 7,970
- Selected model: HistGradientBoosting baseline
- Risk threshold: 0.17
- At-risk customers: 988
- Not-at-risk customers: 6,982
- At-risk percentage: 12.40%

### Voucher assumptions (25% profit margin)

- Voucher cost: ₹200
- Voucher effectiveness assumption: 30%
- Retention period: 6 months
- Profit margin: 25%
- Total budget: ₹200,000
- Eligible customers: 921
- Selected vouchers: 921
- Total voucher spending: ₹184,200
- Remaining budget: ₹15,800

Customers were eligible when expected net value was positive. Eligible customers were
ranked by expected net value, and the list was capped by the voucher budget.

### March versus April

```text
                    Metric  March 2026  April 2026    Change
           Total Customers     8763.00      7970.0   -793.00
         At-Risk Customers     1076.00       988.0    -88.00
        At-Risk Percentage       12.28        12.4      0.12
Eligible Voucher Customers     1259.00       921.0   -338.00
         Selected Vouchers     1000.00       921.0    -79.00
      Voucher Spending (₹)   200000.00    184200.0 -15800.00
      Remaining Budget (₹)        0.00     15800.0  15800.00
```

### Why the March and April results may differ

The same selected model, validation-selected risk threshold and 25% business assumptions were used for both months. The counts can change because the monthly customer records, their behaviour features, predicted churn probabilities and order values differ. The at-risk count is determined by the probability threshold. Voucher eligibility is determined by positive expected net value, which depends on churn probability and order value. The selected voucher count is also limited by the ₹2,00,000 budget.

### Files created

- viva_predictions.csv
- viva_voucher_list.csv

The prediction export has one row per April customer and contains customer_id and
churn_probability. The voucher export contains selected customer IDs and expected net value.


## Task 2 - Updated profit margin (20%)

Only the profit-margin assumption changed. Voucher cost, voucher effectiveness,
retention period and total budget remained unchanged.

- Profit margin: 20%
- Voucher cost: ₹200
- Voucher effectiveness: 30%
- Retention period: 6 months
- Total budget: ₹200,000
- Eligible customers at 20%: 652
- Selected vouchers at 20%: 652
- Voucher spending at 20%: ₹130,400
- Remaining budget at 20%: ₹69,600

### 25% versus 20% comparison

```text
              Metric  25% profit margin  20% profit margin  Change (20% - 25%)
  Eligible customers                921                652                -269
   Selected vouchers                921                652                -269
Voucher spending (₹)             184200             130400              -53800
Remaining budget (₹)              15800              69600               53800
```

A lower profit margin reduces estimated profit per customer. Therefore fewer customers
may qualify with positive expected net value. The exact change is calculated from the
executed April data above.

Task 2 export: viva_voucher_list_20_percent.csv


## Task 3 - Hyderabad monetary values stored in paise

The confirmed Hyderabad records from months 10, 11 and 12 were corrected from paise
to rupees by dividing order_value_inr and discount_used_inr by 100. Original values
were retained in order_value_original and discount_original for audit purposes.

- Confirmed records corrected: 2,899
- Monthly activity records after cleaning: 153,346
- Negative order values after correction: 0
- Negative discount values after correction: 0
- Discounts greater than order values: 0
- Maximum corrected order value: ₹12,300.00
- Average clustering ARI across tested seeds: 0.9973

### Updated customer personas

Persona names are assigned from the observed K=5 behavioural profiles rather than fixed cluster IDs. The cluster with no orders is classified as Inactive / Non-Purchasing; payment-failure and delivery-delay groups are identified from their corresponding features; the remaining clusters are ranked by engagement.

```text
              customer_segment  customer_count  customer_percentage
             Regular / Engaged            8671                43.69
                Low-Engagement            5809                29.27
     Payment & Support Problems            1890                 9.52
   Delivery & Support Problems            3247                16.36
     Inactive / Non-Purchasing             231                 1.16
```

The pre-correction customer-level assignment snapshots have been removed because they do not represent the April paise-corrected clustering run. Regenerate `outputs/candidate_cluster_assignments.csv` and `outputs/customer_segments_final.csv` by running `python run_pipeline.py` before using customer-level persona assignments.
