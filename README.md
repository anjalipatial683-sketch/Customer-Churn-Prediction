# Customer Churn Prediction

This repository contains a Streamlit app for exploring customer churn data and predicting whether a customer may churn using a Random Forest classifier.

## Project files

- `app.py` — Streamlit dashboard and customer churn prediction app.
- `customer_churn.csv` — dataset used by the Streamlit app.
- `requirements.txt` — Python packages required to run the app.
- `course_completion_random_forest.ipynb` — a separate notebook for a Course Completion Random Forest exercise.

> Note: The notebook is a Course Completion project and is not the notebook used by the Customer Churn app. The Streamlit app trains its Customer Churn model from `customer_churn.csv` when it starts.

## Run locally

1. Open this folder in VS Code.
2. Create and activate a virtual environment (optional but recommended).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

The `app.py` file expects `customer_churn.csv` to be in the same folder.

## Model

The app builds a preprocessing and Random Forest classification pipeline. Numeric columns are imputed and scaled; categorical columns are imputed and one-hot encoded. The target column is `churn`.
