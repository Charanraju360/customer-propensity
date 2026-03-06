"""
app.py
------
Streamlit Web Application for Customer Purchase Prediction.

How to run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Purchase Predictor",
    page_icon="🛒",
    layout="centered"
)

# ─────────────────────────────────────────────
# Load Saved Model, Scaler, and Feature List
# ─────────────────────────────────────────────
MODEL_PATH    = os.path.join('models', 'best_model.pkl')
SCALER_PATH   = os.path.join('models', 'scaler.pkl')
FEATURES_PATH = os.path.join('models', 'features.pkl')


@st.cache_resource
def load_artifacts():
    """Load model, scaler, and feature list once and cache them."""
    model    = joblib.load(MODEL_PATH)
    scaler   = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, scaler, features


# ─────────────────────────────────────────────
# UI Header
# ─────────────────────────────────────────────
st.title("🛒 Customer Purchase Prediction")
st.markdown("""
> Predict whether a customer is likely to make a purchase based on their profile.
---
""")

# ─────────────────────────────────────────────
# User Input Form
# ─────────────────────────────────────────────
st.subheader("📋 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age        = st.slider("Age", min_value=18, max_value=80, value=35)
    gender     = st.selectbox("Gender", options=["Male (1)", "Female (0)"])
    income     = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=60000, step=1000)
    purchases  = st.slider("Number of Purchases", min_value=0, max_value=50, value=5)

with col2:
    time_spent = st.slider("Time Spent on Website (mins)", min_value=0, max_value=120, value=30)
    loyalty    = st.selectbox("Loyalty Program Member", options=["Yes (1)", "No (0)"])
    discounts  = st.slider("Discounts Availed", min_value=0, max_value=10, value=2)
    category   = st.selectbox("Product Category", options=["0 - Electronics", "1 - Clothing", "2 - Books", "3 - Sports"])

# Parse encoded values
gender_val   = int(gender.split("(")[1].replace(")", ""))
loyalty_val  = int(loyalty.split("(")[1].replace(")", ""))
category_val = int(category.split(" ")[0])

# ─────────────────────────────────────────────
# Feature Engineering (mirrors training pipeline)
# ─────────────────────────────────────────────
def engineer_features(age, gender, income, purchases, category, time_spent, loyalty, discounts):
    """Apply same feature engineering steps used during training."""
    engagement_score    = purchases + time_spent
    discount_sensitivity = discounts / (purchases + 1)
    income_per_purchase  = income / (purchases + 1)

    raw = {
        'Age'               : age,
        'Gender'            : gender,
        'AnnualIncome'      : income,
        'NumberOfPurchases' : purchases,
        'ProductCategory'   : category,
        'TimeSpentOnWebsite': time_spent,
        'LoyaltyProgram'    : loyalty,
        'DiscountsAvailed'  : discounts,
        'EngagementScore'   : engagement_score,
        'DiscountSensitivity': discount_sensitivity,
        'IncomePerPurchase'  : income_per_purchase,
    }
    return raw


# ─────────────────────────────────────────────
# Predict on Button Click
# ─────────────────────────────────────────────
if st.button("🔍 Predict Purchase Likelihood"):
    try:
        model, scaler, selected_features = load_artifacts()

        # Build raw feature dict
        raw_features = engineer_features(
            age, gender_val, income, purchases,
            category_val, time_spent, loyalty_val, discounts
        )

        # Create DataFrame aligned to all features before scaling
        all_feature_names = [
            'Age', 'Gender', 'AnnualIncome', 'NumberOfPurchases',
            'ProductCategory', 'TimeSpentOnWebsite', 'LoyaltyProgram',
            'DiscountsAvailed', 'EngagementScore', 'DiscountSensitivity',
            'IncomePerPurchase'
        ]
        input_df = pd.DataFrame([raw_features], columns=all_feature_names)

        # Scale using saved scaler
        input_scaled = scaler.transform(input_df)
        input_scaled_df = pd.DataFrame(input_scaled, columns=all_feature_names)

        # Select only the features used during training
        input_final = input_scaled_df[selected_features]

        # Predict
        probability = model.predict_proba(input_final)[0][1]  # P(Purchase=1)
        prediction  = model.predict(input_final)[0]

        # ─────────────────────────────────────────────
        # Display Result
        # ─────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📊 Prediction Result")

        prob_pct = round(probability * 100, 2)

        # Progress bar for visual appeal
        st.metric(label="Purchase Probability", value=f"{prob_pct}%")
        st.progress(probability)

        if prediction == 1:
            st.success("✅  **Likely to Purchase**")
            st.markdown(f"> This customer has a **{prob_pct}%** probability of making a purchase.")
        else:
            st.error("❌  **Not Likely to Purchase**")
            st.markdown(f"> This customer has only a **{prob_pct}%** probability of making a purchase.")

        # Show input summary
        with st.expander("📂 View Input Summary"):
            st.dataframe(pd.DataFrame([raw_features]).T.rename(columns={0: 'Value'}))

    except FileNotFoundError:
        st.warning("⚠️ Model files not found. Please run `main.py` first to train and save the model.")

