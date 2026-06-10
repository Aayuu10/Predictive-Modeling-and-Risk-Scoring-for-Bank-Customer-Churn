import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt

# ── Paths (relative to project root, works on any machine)
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "XGBoost.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data",   "European_Bank.csv")

# ── Load model
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Churn Risk Engine", layout="wide")
st.title("🏦 Bank Customer Churn Risk Engine")

tabs = st.tabs(["🔮 Risk Calculator", "📊 Probability Distribution",
                "📈 Feature Importance", "🔬 What-If Simulator"])

# ── Shared feature input function
def get_customer_inputs(prefix=""):      # ← add prefix parameter
    col1, col2, col3 = st.columns(3)
    with col1:
        credit_score = st.slider("Credit Score",        300, 850, 650, key=f"{prefix}credit_score")
        age          = st.slider("Age",                 18,  92,  38,  key=f"{prefix}age")
        tenure       = st.slider("Tenure (years)",      0,   10,  5,   key=f"{prefix}tenure")
        balance      = st.number_input("Balance ($)",   0.0, 250000.0, 60000.0, key=f"{prefix}balance")
    with col2:
        num_products = st.selectbox("Num of Products",  [1, 2, 3, 4],  key=f"{prefix}num_products")
        has_cr_card  = st.selectbox("Has Credit Card",  [1, 0],        key=f"{prefix}has_cr_card")
        is_active    = st.selectbox("Is Active Member", [1, 0],        key=f"{prefix}is_active")
        salary       = st.number_input("Est. Salary ($)", 0.0, 200000.0, 80000.0, key=f"{prefix}salary")
    with col3:
        geography    = st.selectbox("Geography",        ["France", "Germany", "Spain"], key=f"{prefix}geography")
        gender       = st.selectbox("Gender",           ["Male", "Female"],             key=f"{prefix}gender")

    # Encoding + feature engineering stays the same
    geo_germany       = 1 if geography == "Germany" else 0
    geo_spain         = 1 if geography == "Spain"   else 0
    gender_male       = 1 if gender    == "Male"    else 0
    bal_sal_ratio     = balance / (salary + 1)
    products_tenure   = num_products / (tenure + 1)
    engagement_prod   = is_active * num_products
    age_tenure_ratio  = age / (tenure + 1)
    zero_balance_flag = 1 if balance == 0 else 0

    features = np.array([[credit_score, age, tenure, balance, num_products,
                          has_cr_card, is_active, salary,
                          geo_germany, geo_spain, gender_male,
                          bal_sal_ratio, products_tenure,
                          engagement_prod, age_tenure_ratio, zero_balance_flag]])
    return features

# ── TAB 1: Risk Calculator
with tabs[0]:
    st.subheader("Customer Churn Risk Calculator")
    features = get_customer_inputs(prefix="tab1_") 
    if st.button("Calculate Churn Risk 🔮"):
        proba = model.predict_proba(features)[0][1]
        risk  = "🔴 High Risk" if proba > 0.6 else "🟡 Medium Risk" if proba > 0.35 else "🟢 Low Risk"
        st.metric("Churn Probability", f"{proba:.1%}")
        st.metric("Risk Tier", risk)
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(proba * 100, 1),
            title={"text": "Churn Probability (%)"},
            gauge={"axis": {"range": [0, 100]},
                   "bar":  {"color": "crimson" if proba > 0.6 else "orange" if proba > 0.35 else "green"},
                   "steps":[{"range":[0,35],"color":"#d4edda"},
                             {"range":[35,60],"color":"#fff3cd"},
                             {"range":[60,100],"color":"#f8d7da"}]}))
        st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: Probability Distribution
with tabs[1]:
    st.subheader("Churn Probability Distribution Across Test Set")
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df.drop(columns=["RowNumber","CustomerId","Surname"], errors="ignore", inplace=True)
        df = pd.get_dummies(df, columns=["Geography","Gender"], drop_first=True)
        X = df.drop("Exited", axis=1)
        probas = model.predict_proba(X)[:, 1]
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=probas, nbinsx=40, name="Churn Probability",
                                    marker_color="steelblue", opacity=0.75))
        fig2.update_layout(xaxis_title="Predicted Churn Probability",
                           yaxis_title="Number of Customers")
        st.plotly_chart(fig2, use_container_width=True)

# ── TAB 3: Feature Importance
with tabs[2]:
    st.subheader("SHAP Feature Importance")
    if os.path.exists(DATA_PATH):
        df   = pd.read_csv(DATA_PATH)
        df.drop(columns=["RowNumber","CustomerId","Surname"], errors="ignore", inplace=True)
        df   = pd.get_dummies(df, columns=["Geography","Gender"], drop_first=True)
        X    = df.drop("Exited", axis=1)
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X.sample(200, random_state=42))
        fig3, ax = plt.subplots()
        shap.summary_plot(shap_values, X.sample(200, random_state=42),
                          plot_type="bar", show=False)
        st.pyplot(fig3)

# ── TAB 4: What-If Simulator
with tabs[3]:
    st.subheader("What-If Scenario Simulator")
    st.info("Adjust values below to see how churn probability changes in real time.")
    features_sim = get_customer_inputs(prefix="tab4_")
    proba_sim    = model.predict_proba(features_sim)[0][1]
    st.metric("Live Churn Probability", f"{proba_sim:.1%}")
    st.progress(float(proba_sim))