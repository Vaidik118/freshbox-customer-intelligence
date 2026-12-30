# FreshBox Customer Intelligence and Retention Strategy
## Business Report

### 1. Executive Summary

FreshBox analysed customer behaviour, churn risk, and city-level order demand to support better retention and operational decisions. The project identified five customer segments, developed a churn prediction model, forecast daily orders across 12 cities, and selected 1,000 customers for a proposed retention voucher campaign.

The proposed campaign uses a ₹2,00,000 budget. Under the assumed 30% voucher effectiveness, the selected Month 15 customers have a model-estimated expected net value of approximately ₹2.60 lakh. This is a business estimate, not guaranteed revenue or proven voucher impact.

### 2. Key Business Findings

**Customer segments**

The analysis identified five customer groups among 19,848 customers:

| Customer Segment | Customers | Share | Historical Churn Rate |
|---|---:|---:|---:|
| Regular / Engaged | 8,671 | 43.69% | 18.89% |
| Low-Engagement | 5,809 | 29.27% | 6.21% |
| Payment & Support Problems | 1,890 | 9.52% | 9.63% |
| Delivery & Support Problems | 3,247 | 16.36% | 18.65% |
| Inactive / Non-Purchasing | 231 | 1.16% | 10.37% |

Regular / Engaged has the highest observed historical churn rate (18.89%), closely followed by Delivery & Support Problems (18.65%). The segment-level rates are descriptive and should be reviewed alongside the small subgroup counts and underlying cluster profiles. Low-Engagement customers may benefit from personalised offers and engagement campaigns.

**Churn risk**

The selected Gradient Boosting model achieved ROC-AUC of 0.8016 and PR-AUC of 0.3175 on the historical Month 14 test set. At the selected 0.15 threshold, it identified 48.75% of actual churners, with 29.70% precision.

For Month 15, 1,306 of 8,763 customers (14.9%) were classified as At Risk. These customers provide a focused group for retention review.

**City order forecasting**

The Random Forest forecasting model achieved a validation MAE of 10.74 orders and WAPE of 17.16%, compared with 14.01 and 22.39% respectively for the seasonal-naive baseline. The model generated 336 daily predictions covering 12 cities from June 1 to June 28, 2026.

This forecast is a historical project output, not a prediction for upcoming dates.

### 3. Retention Campaign and Estimated Value

The proposed voucher strategy ranks customers by expected net value and selects eligible customers within the budget.

| Business Assumption | Value |
|---|---:|
| Voucher per customer | ₹200 |
| Maximum budget | ₹2,00,000 |
| Maximum vouchers | 1,000 |
| Assumed voucher effectiveness | 30% |
| Retention period | 6 months |
| Profit margin | 25% |

Month 15 selection results:

- Eligible customers: 1,258
- Selected customers: 1,000
- Budget used: ₹2,00,000
- Model-estimated expected net value: ₹2,59,758.91

In the historical Month 14 evaluation, 255 of the 1,000 selected customers subsequently churned, a 25.50% churn rate compared with 8.94% overall. Under the same business assumptions, the estimated net value was ₹2,31,293.50. A 500-run random-allocation benchmark produced an average estimated net value of approximately −₹1,00,151.

These figures are assumption-based estimates. They do not prove that vouchers would have prevented churn or generated the estimated profit.

### 4. Recommended Business Actions

1. **Prioritise service recovery:** Investigate payment failures and support complaints in Payment & Support Problems, and delivery delays in Delivery & Support Problems.
2. **Run targeted retention campaigns:** Start with the 1,000 selected customers, while tracking voucher use, repeat orders, and contribution margin.
3. **Improve engagement:** Use personalised reminders and relevant offers for Low-Engagement customers.
4. **Protect loyal customers:** Continue loyalty and referral programmes for Regular / Engaged customers, and monitor service quality across the delivery-problem group.
5. **Use demand forecasts carefully:** Apply city-level forecasts to historical planning analysis and refresh the model with recent data before operational deployment.

### 5. Risks and Limitations

- Voucher effectiveness of 30%, six-month retention, and 25% profit margin are business assumptions, not experimentally verified values.
- A controlled A/B test is needed to measure the actual incremental effect of vouchers.
- Churn predictions are probabilistic. Some customers classified as At Risk will not churn, while some other customers may churn without being flagged.
- The clustering silhouette score was modest, so personas should be treated as practical customer groupings rather than perfectly separated types.
- The five-persona solution is an interpretation of K-Means groups. The labels describe dominant behavioural patterns and are not ground-truth customer classes.
- The June 2026 forecast is historical and should not be presented as a current forecast.

### 6. Conclusion

FreshBox can use customer segmentation, churn risk, and expected customer value to make retention decisions more systematically. The recommended next step is a controlled voucher pilot with clear measurement of redemption, incremental retention, and profitability before scaling the campaign.
