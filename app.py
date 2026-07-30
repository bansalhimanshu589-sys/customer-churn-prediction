import streamlit as st
import joblib
import pandas as pd

# Page Settings (Ye hamesha sabse pehle aata hai)
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load Model
model = joblib.load("customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("📊 Customer Churn Prediction System")
st.markdown("### Predict whether a customer is likely to stay or leave the company.")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("ℹ️ Project Information")
    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Frontend:** Streamlit")
    st.write("**Language:** Python")
    st.write("**Libraries:** Pandas, Scikit-learn, Joblib")
    st.markdown("---")
    st.info("Fill all customer details and click **Predict Churn**.")

# Customer Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.number_input("Tenure", min_value=0)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])

multiple_lines = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["No", "Yes", "No internet service"]
)

device_protection = st.selectbox(
    "Device Protection",
    ["No", "Yes", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"]
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["No", "Yes", "No internet service"]
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["No", "Yes", "No internet service"]
)
contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0
)

if st.button("🔍 Predict Churn"):

    data = pd.DataFrame({
        "gender": [1 if gender == "Male" else 0],
        "SeniorCitizen": [senior],
        "Partner": [1 if partner == "Yes" else 0],
        "Dependents": [1 if dependents == "Yes" else 0],
        "tenure": [tenure],
        "PhoneService": [1 if phone_service == "Yes" else 0],
        "MultipleLines": [
            0 if multiple_lines == "No"
            else 1 if multiple_lines == "Yes"
            else 2
        ],
        "InternetService": [
            0 if internet_service == "DSL"
            else 1 if internet_service == "Fiber optic"
            else 2
        ],
        "OnlineSecurity": [
            0 if online_security == "No"
            else 1 if online_security == "Yes"
            else 2
        ],
        "OnlineBackup": [
            0 if online_backup == "No"
            else 1 if online_backup == "Yes"
            else 2
        ],
        "DeviceProtection": [
            0 if device_protection == "No"
            else 1 if device_protection == "Yes"
            else 2
        ],
        "TechSupport": [
            0 if tech_support == "No"
            else 1 if tech_support == "Yes"
            else 2
        ],
        "StreamingTV": [
            0 if streaming_tv == "No"
            else 1 if streaming_tv == "Yes"
            else 2
        ],
        "StreamingMovies": [
            0 if streaming_movies == "No"
            else 1 if streaming_movies == "Yes"
            else 2
        ],
        "Contract": [
            0 if contract == "Month-to-month"
            else 1 if contract == "One year"
            else 2
        ],
        "PaperlessBilling": [1 if paperless == "Yes" else 0],
        "PaymentMethod": [
            0 if payment == "Electronic check"
            else 1 if payment == "Mailed check"
            else 2 if payment == "Bank transfer (automatic)"
            else 3
        ],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
        })

    data[["tenure", "MonthlyCharges", "TotalCharges"]] = scaler.transform(
        data[["tenure", "MonthlyCharges", "TotalCharges"]]
    )

    prediction = model.predict(data)

    # Prediction Probability
    probability = model.predict_proba(data)

    st.markdown("---")
    st.subheader("📋 Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to Churn")
        st.write(f"**Confidence:** {probability[0][1]*100:.2f}%")
    else:
        st.success("✅ Customer is likely to Stay")
        st.write(f"**Confidence:** {probability[0][0]*100:.2f}%")

    st.progress(float(max(probability[0])))