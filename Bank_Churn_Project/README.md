# Unified Mentor — Bank Customer Churn Prediction

## Objective
Analyse customer churn and compare supervised learning models using the supplied European_Bank.csv dataset.

## Dataset profile
- 10,000 rows; 14 columns
- Target: Exited (1 = exited, 0 = retained)
- Churn rate: 20.37%
- Missing cells: 0; duplicate rows: 0

## Privacy
Raw CSV is excluded from this repository because it contains customer identifiers and surnames. Upload the CSV inside the Streamlit app when using it.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Upload European_Bank.csv in the app.

## Reproduce comparison
```bash
python src/train_model.py --data European_Bank.csv
```
See outputs/ for metrics, EDA summary, data dictionary and charts. Split is stratified 80/20 with random_state=42. CustomerId, Surname and constant Year are excluded from predictors.

Model scores are dataset-specific and do not prove causation or guarantee future outcomes. Risk thresholds in the app are illustrative only.
