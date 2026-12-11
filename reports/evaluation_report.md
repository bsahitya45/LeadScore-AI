# LeadScore AI — Model Evaluation Report

## 1. Project Overview

LeadScore AI is a machine-learning application designed to prioritize coaching institute enquiries based on their likelihood of joining.

The model predicts a conversion probability and converts it into a lead score between 0 and 100. It also provides the top three contributing reasons and a suggested next action.

## 2. Dataset Description

- Total records: 2,000
- Training records: 1,600
- Testing records: 400
- Dataset type: Synthetic data
- Positive conversion rate: 62.3%
- Train-test split: 80:20

The dataset contains enquiry information such as course, source, response time, follow-ups, location, demo attendance, budget fit and urgency.

## 3. Model Performance

The model was evaluated on 400 held-out test records.

| Metric    | Result |
| --------- | -----: |
| Accuracy  | 70.00% |
| Precision | 72.16% |
| Recall    | 84.34% |
| F1 Score  | 77.78% |
| ROC-AUC   | 74.33% |

## 4. Confusion Matrix

| Actual / Predicted | Not Joined | Joined |
| ------------------ | ---------: | -----: |
| Not Joined         |         70 |     81 |
| Joined             |         39 |    210 |

The model correctly identified 210 enquiries that joined and 70 enquiries that did not join.

It incorrectly predicted 81 non-joining enquiries as joining, and missed 39 enquiries that eventually joined.

## 5. Interpretation

- Accuracy of 70% means that 70% of test predictions were correct.
- Precision of 72.16% means that approximately 72% of predicted joiners actually joined.
- Recall of 84.34% means that the model identified approximately 84% of actual joiners.
- F1 score of 77.78% balances precision and recall.
- ROC-AUC of 74.33% indicates moderate ability to distinguish between the two outcome classes.

Recall is particularly useful in lead scoring because missing a potentially interested student may result in a lost admission opportunity.

## 6. Lead Score and Suggested Actions

The model converts predicted conversion probability into a score from 0 to 100.

- 70–100: High priority — call today.
- 40–69: Medium priority — send fee details.
- 0–39: Low priority — follow up in 3 days.

The application also provides three contributing reasons for each prediction.

These reasons explain model associations and should not be interpreted as proof of causation.

## 7. Cost Estimate

Estimated inference cost for 100 requests:

- Local CPU inference: $0 in per-request API fees.
- Electricity, hosting, infrastructure and maintenance are excluded.

A deployed service may have additional hosting costs.

## 8. Limitations

- The dataset is synthetic and does not represent actual student behaviour.
- The model may learn artificial patterns introduced during data generation.
- The evaluation results should not be treated as expected real-world performance.
- Predictions are estimates and cannot guarantee admission conversion.
- Model explanations are based on feature contributions, not causal evidence.

## 9. Improvements with Real-World Data

If actual coaching institute enquiry data becomes available:

1. Collect historical enquiries and verified joining outcomes.
2. Clean missing values, duplicates and inconsistent categories.
3. Check for class imbalance and data leakage.
4. Use time-based validation to simulate future enquiries.
5. Compare multiple algorithms and tune the decision threshold.
6. Evaluate precision, recall, F1, ROC-AUC and calibration.
7. Monitor model performance after deployment.
8. Protect student information and obtain appropriate permission for data use.

## 10. Conclusion

LeadScore AI demonstrates an end-to-end lead scoring workflow using synthetic enquiry data, machine learning, FastAPI and Streamlit.

The application generates lead scores, explains important contributing factors and recommends follow-up actions. Further validation with real historical enquiry data is necessary before using it for actual admissions decisions.

## Additional Evaluation: 20 Test Cases

A separate set of 20 enquiry examples was evaluated using the trained model.

| Metric               | Result |
| -------------------- | -----: |
| Number of test cases |     20 |
| Accuracy             | 70.00% |
| Precision            | 75.00% |
| Recall               | 85.71% |
| F1 Score             | 80.00% |

### Confusion Matrix

|                   | Predicted Not Joined | Predicted Joined |
| ----------------- | -------------------: | ---------------: |
| Actual Not Joined |                    2 |                4 |
| Actual Joined     |                    2 |               12 |

### Interpretation

The model correctly classified 14 out of 20 enquiries. It identified 12 of the 14 students who actually joined, giving a recall of 85.71%. Its precision was 75%, meaning three out of every four enquiries predicted as likely to join actually joined in this small test set.

The sample contains only 20 cases, so these results should be interpreted cautiously. The main evaluation metrics reported above are based on the larger held-out test set of 400 enquiries.
