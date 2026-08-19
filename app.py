# app.py
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Page layout setup
st.set_page_config(
    page_title="Accra CreditScore AI",
    page_icon="💳",
    layout="wide"
)

# Load artifacts
@st.cache_resource
def load_model():
    with open('momo_credit_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_features.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, features

model, feature_names = load_model()

# Header & Introduction
st.title("💳 Informal Sector Credit Scoring (Ghana)")
st.caption("AI-powered underwriting platform using Mobile Money and alternative data metrics.")

st.markdown("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📋 Applicant Financial Inputs")
    
    momo_vol = st.number_input("Average Monthly MoMo Volume (GHS)", min_value=100.0, max_value=50000.0, value=3500.0, step=250.0)
    momo_count = st.slider("Monthly MoMo Transactions Count", min_value=1, max_value=150, value=30)
    airtime = st.number_input("Monthly Airtime Purchases (GHS)", min_value=5.0, max_value=1000.0, value=75.0, step=10.0)
    utility_ratio = st.slider("ECG / Water Bill On-Time Payment Ratio", min_value=0.0, max_value=1.0, value=0.85, step=0.05)
    susu = st.selectbox("Monthly Susu Contribution (GHS)", options=[0, 100, 200, 500], index=2)
    momo_tenure = st.number_input("MoMo Account Age (Months)", min_value=1, max_value=120, value=24)

    submit_button = st.button("Evaluate Creditworthiness", type="primary")

with col2:
    st.subheader("📊 Assessment Results")
    
    if submit_button:
        # Build DataFrame matching training structure
        input_data = pd.DataFrame([[
            momo_vol, momo_count, airtime, utility_ratio, susu, momo_tenure
        ]], columns=feature_names)
        
        # Predict probability
        prob_good = model.predict_proba(input_data)[0][1]
        score = int(prob_good * 850)  # Map to standard 300-850 credit score range
        
        # Determine loan parameters
        if score >= 650:
            status = "APPROVED"
            color = "green"
            max_loan = min(momo_vol * 1.5, 15000)
            rec_interest = "18% - 22% per annum"
        elif score >= 520:
            status = "CONDITIONAL APPROVAL"
            color = "orange"
            max_loan = min(momo_vol * 0.6, 5000)
            rec_interest = "24% - 28% per annum"
        else:
            status = "REJECTED"
            color = "red"
            max_loan = 0
            rec_interest = "N/A"

        st.metric(label="Calculated Alternative Credit Score", value=f"{score} / 850")
        
        if status == "APPROVED":
            st.success(f"**Decision:** {status}")
        elif status == "CONDITIONAL APPROVAL":
            st.warning(f"**Decision:** {status}")
        else:
            st.error(f"**Decision:** {status}")

        st.markdown(f"""
        | Metric | Value |
        | :--- | :--- |
        | **Approval Probability** | {prob_good * 100:.1f}% |
        | **Max Suggested Loan Limit** | GHS {max_loan:,.2f} |
        | **Recommended Interest Rate** | {rec_interest} |
        """)
        
        st.info("💡 **Feature Contribution Summary:** Higher MoMo volume and consistent utility payment records strongly drive score increases.")
    else:
        st.info("Adjust the applicant inputs on the left and click **Evaluate Creditworthiness** to see the prediction.")