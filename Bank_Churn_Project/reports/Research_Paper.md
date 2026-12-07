# Predictive Modeling for Bank Customer Churn: A Comparative Machine Learning Study

## Abstract
This study compares Logistic Regression, Decision Tree, Random Forest and Gradient Boosting on the Unified Mentor European_Bank.csv dataset. The target Exited indicates whether a customer left the bank. A stratified 80/20 holdout set and five-fold stratified cross-validation were used. Gradient Boosting achieved the highest holdout ROC-AUC in this run (0.861).

## 1. Introduction
Predictive analytics can help banks prioritize review of customers whose recorded characteristics resemble those of past customers who exited. Predictions are not causal explanations or guarantees.

## 2. Dataset
The data contains 10,000 rows and 14 columns, with 2,037 exited and 7,963 retained customers. Churn prevalence is 20.37%. There are 0 missing cells and 0 duplicate rows. CustomerId, Surname and constant Year were excluded from predictors.

## 3. Method
Numeric predictors were median-imputed and standardized; categorical predictors were most-frequent imputed and one-hot encoded. Four classifiers were trained with an 80/20 stratified split (random_state=42). Metrics were accuracy, precision, recall, F1 and ROC-AUC. Five-fold stratified cross-validation used ROC-AUC.

## 4. Results
Full holdout and cross-validation results are in outputs/model_comparison.csv and outputs/cross_validation.csv. The leading holdout ROC-AUC was 0.861 for Gradient Boosting. Precision and recall reflect different error trade-offs and should be considered with the cost of retention interventions.

## 5. Explainability
Permutation importance measures the change in holdout ROC-AUC when a feature is shuffled. The ranking is in outputs/permutation_feature_importance.csv. This indicates model-specific predictive contribution, not causality.

## 6. Limitations
This is a static dataset. Random holdout evaluation does not establish performance on future periods. Probability calibration, threshold selection, fairness analysis and external/temporal validation are recommended before operational use.

## 7. Conclusion
The workflow demonstrates churn analysis and classification using the supplied dataset. Results are specific to this file, preprocessing choices and split.
