import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "xgboost.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")
st.title("📉 Customer Churn Predictor")
st.markdown("Fill in the customer details below to predict whether they are likely to churn.")

st.header("Account Info")
col1, col2, col3 = st.columns(3)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
with col2:
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
with col3:
    tenure = st.slider("Tenure (months)", 0, 72, 12)

st.header("Services")
col4, col5, col6 = st.columns(3)
with col4:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
with col5:
    security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
with col6:
    support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

st.header("Billing")
col7, col8 = st.columns(2)
with col7:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
with col8:
    monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
    total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=monthly * tenure, step=1.0)

st.divider()

if st.button("Predict Churn", type="primary", use_container_width=True):
    payload = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    model = load_model()
    df = pd.DataFrame([payload])
    proba = float(model.predict_proba(df)[0, 1])
    prediction = int(model.predict(df)[0])

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ This customer is likely to **Churn**")
    else:
        st.success(f"✅ This customer is likely to **Stay**")

    st.metric("Churn Probability", f"{proba * 100:.1f}%")
    st.progress(proba)

    with st.expander("See input summary"):
        st.json(payload)
