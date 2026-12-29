# FreshBox April 2026 Follow-up — Technical Report

**Project:** FreshBox Customer Intelligence  
**Repository:** `Vaidik118/freshbox-customer-intelligence`  
**Notebook:** `notebooks/freshbox-followup-april-2026(15).ipynb`  
**Reporting basis:** Executed notebook outputs and its final deliverable-validation cell.

---

## 1. Executive summary

The FreshBox follow-up notebook completes the April 2026 customer-scoring workflow, generates voucher lists under two profit-margin assumptions, documents the Hyderabad monetary-unit correction, and validates the exported deliverables.

The executed notebook's final summary reports:

| Item | Result |
|---|---:|
| April customers scored | 7,970 |
| Customers classified as at risk | 988 |
| At-risk share | 12.40% |
| Selected model | HistGradientBoosting baseline |
| Validation-selected risk threshold | 0.17 |
| Hyderabad paise records corrected | 2,899 |
| Voucher list at 25% profit margin | 921 customers |
| Voucher list at 20% profit margin | 652 customers |

These are the results recorded in the executed notebook. They describe the notebook's run and assumptions; they should not be interpreted as a guarantee of future churn or voucher outcomes.

## 2. Data preprocessing and quality controls

The follow-up work includes data-cleaning and validation steps intended to reduce avoidable data-quality problems before analysis and prediction.

Key controls in the final notebook include:

- Checked CSV loading with required-column validation.
- Checked CSV export and reload validation.
- Separation of invalid negative delivery-delay values from genuinely missing values, so invalid measurements are not silently treated as valid numeric observations.
- Retention of data-quality flags for auditing and investigation rather than automatically treating every flagged observation as a modelling feature.
- Validation of the April scoring input and the customer identifiers used in exported results.

The notebook uses exception handling around file loading and exporting so that missing files, invalid schemas, or failed output checks produce actionable errors instead of silently continuing.

## 3. Hyderabad monetary-unit correction

The notebook addresses the Hyderabad monetary-value issue in which selected order and discount values were stored in paise rather than rupees.

For the confirmed records from months 10, 11 and 12:

- `order_value_inr` and `discount_used_inr` are converted from paise to rupees by dividing by 100.
- Original values are retained in audit columns (`order_value_original` and `discount_original`).
- A correction flag records which rows were adjusted.
- The corrected values are used before downstream outlier review and customer-level aggregation.

The executed notebook reports **2,899 corrected records**. It also generates updated customer-persona notes and clustering-stability information from the corrected data.

## 4. Churn modelling and model selection

The notebook compares churn-classification approaches using a time-aware validation workflow. It includes GridSearchCV-based tuning and compares candidate models using average precision / PR-AUC, which is useful when the positive churn class is less common than the non-churn class.

The executed notebook's final April scoring summary identifies:

- **Selected model:** HistGradientBoosting baseline
- **Risk threshold:** 0.17, selected using validation data

The selected model is used to score the April customer records. The notebook applies the selected threshold to assign risk status and exports the resulting customer-level predictions.

This report does not add separate test metrics that are not present in the final execution summary cited above.

## 5. April 2026 customer scoring

The April input is scored customer by customer. The notebook's final output reports:

- **7,970** customers scored.
- **988** customers classified as `At Risk`.
- **12.40%** at-risk share, calculated as 988 divided by 7,970.
- Prediction probabilities are checked to ensure they fall between 0 and 1.
- Customer IDs are checked for uniqueness in the exported prediction file.

The prediction output is saved as:

`outputs/viva_predictions.csv`

The final validation cell reloads the CSV and checks the expected row count, unique customer IDs, and probability range.

## 6. Voucher selection and profit-margin comparison

The voucher workflow uses a voucher cost of **₹200** and a total budget of **₹2,00,000**. The notebook creates two lists so the original 25% profit-margin scenario can be compared with the updated 20% assumption.

| Metric | 25% profit margin | 20% profit margin |
|---|---:|---:|
| Selected voucher customers | 921 | 652 |
| Voucher cost per customer | ₹200 | ₹200 |
| Total voucher spending | ₹1,84,200 | ₹1,30,400 |
| Remaining from ₹2,00,000 budget | ₹15,800 | ₹69,600 |

The 20% scenario is the updated follow-up assumption and its list should be treated as the primary updated voucher deliverable. The 25% list is retained for comparison.

The notebook checks that voucher customer IDs are unique and that total voucher spending does not exceed the budget.

Exported files:

- `outputs/viva_voucher_list.csv` — 25% comparison list.
- `outputs/viva_voucher_list_20_percent.csv` — updated 20% list.

## 7. Generated deliverables and validation

The notebook's final validation cell checks that all four required deliverables exist and are non-empty. It then reloads the CSV outputs and applies data-integrity and budget checks.

| Deliverable | Validated result |
|---|---|
| `viva_predictions.csv` | 7,970 rows; unique customer IDs; probabilities in [0, 1] |
| `viva_voucher_list.csv` | 921 rows; unique customer IDs; within budget |
| `viva_voucher_list_20_percent.csv` | 652 rows; unique customer IDs; within budget |
| `task_notes.md` | File exists and is non-empty |

The notebook's final validation output states: **“All final submission checks passed.”**

## 8. Repository layout

Recommended locations for the follow-up artifacts:

```text
freshbox-customer-intelligence/
├── task_notes.md
├── notebooks/
│   ├── freshbox_ml_capstone.ipynb
│   └── freshbox-followup-april-2026(15).ipynb
├── outputs/
│   ├── viva_predictions.csv
│   ├── viva_voucher_list.csv
│   └── viva_voucher_list_20_percent.csv
└── reports/
    └── FreshBox_Final_Fix_Report.md
```

Keep the original capstone notebook. The April follow-up notebook is an additional notebook, not a replacement.

## 9. Conclusion

The executed follow-up notebook records completion of April 2026 scoring for 7,970 customers, generation of both voucher scenarios, correction of 2,899 Hyderabad monetary records, and successful validation of the four notebook-generated deliverables.

The updated 20% profit-margin voucher list is the primary voucher output for the follow-up task. The 25% list is preserved as a comparison scenario. The notebook-generated `task_notes.md` should be uploaded alongside the CSV outputs, while this report provides a separate technical overview.
