import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")

st.title("Customer Churn Prediction")
st.write("Customer data ka analysis karein aur naye customer ke churn hone ki prediction dekhein.")

DATA_FILE = "customer_churn.csv"
TARGET = "churn"
NUMERIC_FEATURES = ["age", "tenure_months", "monthly_charges", "support_calls"]
CATEGORICAL_FEATURES = ["contract", "internet_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"CSV mein ye columns missing hain: {missing}")

    data = data[required].copy()
    data["monthly_charges"] = (
        data["monthly_charges"].astype(str).str.replace("₹", "", regex=False).str.strip()
    )
    data["monthly_charges"] = pd.to_numeric(data["monthly_charges"], errors="coerce")

    # Category values ko consistent format mein lana
    data["contract"] = data["contract"].astype(str).str.strip().str.lower()
    data["contract"] = data["contract"].replace({
        "month to month": "month-to-month",
        "month-to-month": "month-to-month",
        "one year": "one year",
        "two year": "two year"
    })
    data["internet_type"] = data["internet_type"].astype(str).str.strip().str.lower()
    data["internet_type"] = data["internet_type"].replace({"fibre": "fiber"})
    data[TARGET] = data[TARGET].astype(str).str.strip().str.lower().str.capitalize()
    data = data[data[TARGET].isin(["Yes", "No"])]
    data = data.drop_duplicates()
    return data

@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return model, X_test, y_test, predictions, accuracy

try:
    df = load_data()
    model, X_test, y_test, y_pred, accuracy = train_model(df)
except Exception as error:
    st.error(f"App load nahi ho paayi: {error}")
    st.info("app.py aur customer_churn.csv ko ek hi folder mein rakhein.")
    st.stop()

# Dashboard metrics
st.subheader("Customer Churn Dashboard")
total_customers = len(df)
churned = int((df[TARGET] == "Yes").sum())
not_churned = int((df[TARGET] == "No").sum())
churn_rate = (churned / total_customers * 100) if total_customers else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", total_customers)
c2.metric("Churned Customers", churned)
c3.metric("Active Customers", not_churned)
c4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Churn Distribution")
    churn_counts = df[TARGET].value_counts().reindex(["Yes", "No"], fill_value=0)
    st.bar_chart(churn_counts)
with right:
    st.subheader("Contract-wise Churn")
    contract_churn = pd.crosstab(df["contract"], df[TARGET])
    st.bar_chart(contract_churn)

with st.expander("Customer CSV Data dekhein"):
    st.dataframe(df, use_container_width=True)

st.divider()
st.subheader("Model Performance")
st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])
cm_df = pd.DataFrame(cm, index=["Actual No", "Actual Yes"], columns=["Predicted No", "Predicted Yes"])
st.write("Confusion Matrix")
st.dataframe(cm_df, use_container_width=True)

st.write("Classification Report")
report = classification_report(y_test, y_pred, labels=["No", "Yes"], output_dict=True, zero_division=0)
st.dataframe(pd.DataFrame(report).transpose().round(2), use_container_width=True)

st.divider()
st.subheader("Predict Customer Churn")
st.write("Naye customer ki details bharein:")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        tenure = st.number_input("Tenure (months)", min_value=0.0, max_value=120.0, value=12.0, step=1.0)
        monthly_charges = st.number_input("Monthly Charges (₹)", min_value=0.0, max_value=100000.0, value=800.0, step=10.0)
    with col2:
        support_calls = st.number_input("Support Calls", min_value=0, max_value=100, value=2, step=1)
        contract_options = sorted(df["contract"].dropna().unique().tolist())
        internet_options = sorted(df["internet_type"].dropna().unique().tolist())
        contract = st.selectbox("Contract", contract_options)
        internet_type = st.selectbox("Internet Type", internet_options)
    submitted = st.form_submit_button("Predict Churn")

if submitted:
    customer = pd.DataFrame([{
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "contract": contract,
        "internet_type": internet_type
    }], columns=FEATURES)

    prediction = model.predict(customer)[0]
    probabilities = model.predict_proba(customer)[0]
    class_probabilities = dict(zip(model.named_steps["classifier"].classes_, probabilities))
    churn_probability = float(class_probabilities.get("Yes", 0)) * 100

    if prediction == "Yes":
        st.error("Prediction: Customer ke churn hone ki sambhavna hai.")
    else:
        st.success("Prediction: Customer ke churn na hone ki sambhavna hai.")
    st.metric("Churn Probability", f"{churn_probability:.2f}%")
    st.progress(int(round(churn_probability)))
    st.caption("Note: Ye prediction trained Random Forest model ke estimate par based hai.")
