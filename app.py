import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import matplotlib.pyplot as plt

# Load files
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('explainer.pkl', 'rb') as f:
    explainer = pickle.load(f)
with open('columns.json', 'r') as f:
    all_cols = json.load(f)

# Page config
st.set_page_config(
    page_title="ChurnSense",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: #374151 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }

    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        letter-spacing: 0.07em !important;
        text-transform: uppercase !important;
    }
    [data-testid="stMetricValue"] {
        color: #111827 !important;
        font-size: 24px !important;
        font-weight: 700 !important;
    }

    h1 {
        color: #111827 !important;
        font-size: 26px !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    h2, h3 {
        color: #1f2937 !important;
        font-weight: 600 !important;
    }
    hr {
        border-color: #e2e8f0 !important;
        margin: 1.5rem 0 !important;
    }
    .stProgress > div > div {
        border-radius: 99px !important;
    }
    .section-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6b7280;
        margin-bottom: 1rem;
    }
    .risk-high {
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #dc2626;
        padding: 5px 14px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.05em;
        display: inline-block;
    }
    .risk-medium {
        background: #fffbeb;
        border: 1px solid #fde68a;
        color: #d97706;
        padding: 5px 14px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.05em;
        display: inline-block;
    }
    .risk-low {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        color: #16a34a;
        padding: 5px 14px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.05em;
        display: inline-block;
    }
    .insight-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        font-size: 13px;
        color: #1e40af;
        margin: 1rem 0;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div style="margin-bottom:2rem;padding-bottom:1.5rem;
            border-bottom:1px solid #e2e8f0;">
    <div style="font-size:11px;font-weight:600;letter-spacing:0.1em;
                text-transform:uppercase;color:#3b82f6;margin-bottom:6px;">
        CUSTOMER ANALYTICS PLATFORM
    </div>
    <h1 style="margin:0;padding:0;">ChurnSense</h1>
    <p style="color:#6b7280;font-size:14px;margin-top:6px;max-width:600px;">
        Predict customer churn risk, understand what drives it, 
        and simulate the impact of retention strategies in real time.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("""
<div style="margin-bottom:1.5rem;padding-bottom:1rem;
            border-bottom:1px solid #e2e8f0;">
    <div style="font-size:11px;font-weight:600;letter-spacing:0.08em;
                text-transform:uppercase;color:#3b82f6;">
        CUSTOMER PROFILE
    </div>
    <div style="font-size:12px;color:#9ca3af;margin-top:4px;">
        Adjust parameters to analyze risk
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    "<p style='font-size:11px;font-weight:600;color:#374151;"
    "text-transform:uppercase;letter-spacing:0.05em;'>Account</p>",
    unsafe_allow_html=True)
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18, 120, 65)
total_charges = tenure * monthly_charges

st.sidebar.markdown(
    "<p style='font-size:11px;font-weight:600;color:#374151;"
    "text-transform:uppercase;letter-spacing:0.05em;margin-top:1rem;'>Services</p>",
    unsafe_allow_html=True)
contract = st.sidebar.selectbox("Contract Type",
    ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service",
    ["DSL", "Fiber optic", "No"])
tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No"])
online_security = st.sidebar.selectbox("Online Security", ["Yes", "No"])
online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No"])
payment = st.sidebar.selectbox("Payment Method",
    ["Electronic check", "Mailed check",
     "Bank transfer (automatic)", "Credit card (automatic)"])

st.sidebar.markdown(
    "<p style='font-size:11px;font-weight:600;color:#374151;"
    "text-transform:uppercase;letter-spacing:0.05em;margin-top:1rem;'>Demographics</p>",
    unsafe_allow_html=True)
senior = st.sidebar.checkbox("Senior Citizen")
dependents = st.sidebar.checkbox("Has Dependents")
partner = st.sidebar.checkbox("Has Partner")

# Encode inputs
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
yn_map = {"Yes": 1, "No": 0}
payment_map = {
    "Bank transfer (automatic)": 0,
    "Credit card (automatic)": 1,
    "Electronic check": 2,
    "Mailed check": 3}

input_data = {
    'SeniorCitizen': int(senior),
    'Partner': int(partner),
    'Dependents': int(dependents),
    'tenure': tenure,
    'OnlineSecurity': yn_map[online_security],
    'OnlineBackup': yn_map[online_backup],
    'TechSupport': yn_map[tech_support],
    'Contract': contract_map[contract],
    'PaymentMethod': payment_map[payment],
    'MonthlyCharges': monthly_charges,
    'TotalCharges': float(total_charges),
    'InternetService': internet_map[internet],
}

row = pd.DataFrame([{col: input_data.get(col, 0) for col in all_cols}])
prob = model.predict_proba(row)[0][1]

# Risk level
if prob >= 0.7:
    risk_label = "HIGH RISK"
    risk_class = "risk-high"
    bar_color = "#ef4444"
elif prob >= 0.4:
    risk_label = "MEDIUM RISK"
    risk_class = "risk-medium"
    bar_color = "#f59e0b"
else:
    risk_label = "LOW RISK"
    risk_class = "risk-low"
    bar_color = "#22c55e"

# Metrics
st.markdown('<div class="section-label">Risk Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Churn Probability", f"{prob*100:.1f}%")
col2.metric("Risk Assessment", risk_label)
col3.metric("Customer Tenure", f"{tenure} months")
col4.metric("Annual Revenue at Risk", f"${monthly_charges * 12:,.0f}")

st.progress(float(prob))

# Dynamic insight box
if prob >= 0.7:
    insight = (f"This customer is at high risk of churning. "
               f"The model predicts a {prob*100:.0f}% probability of churn. "
               f"Immediate retention action is recommended.")
elif prob >= 0.4:
    insight = (f"This customer shows moderate churn signals. "
               f"A proactive outreach with a targeted offer could "
               f"significantly reduce their {prob*100:.0f}% churn probability.")
else:
    insight = (f"This customer is likely to stay. "
               f"Churn probability is low at {prob*100:.0f}%. "
               f"Standard engagement is sufficient.")

st.markdown(f'<div class="insight-box">{insight}</div>',
            unsafe_allow_html=True)

st.divider()

# SHAP
st.markdown('<div class="section-label">Churn Driver Analysis</div>',
            unsafe_allow_html=True)
st.markdown(
    "<p style='font-size:13px;color:#6b7280;margin-bottom:1rem;'>"
    "Features pushing this customer toward or away from churn. "
    "Red bars increase churn risk. Blue bars decrease churn risk.</p>",
    unsafe_allow_html=True)

shap_values = explainer.shap_values(row)

fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor('#ffffff')
ax.set_facecolor('#ffffff')

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[0,:,1],
        base_values=explainer.expected_value[1],
        data=row.iloc[0],
        feature_names=all_cols
    ),
    max_display=8,
    show=False
)

for text in ax.get_xticklabels() + ax.get_yticklabels():
    text.set_color('#374151')
    text.set_fontsize(10)
for spine in ax.spines.values():
    spine.set_edgecolor('#e2e8f0')

plt.tight_layout()
st.pyplot(fig)
plt.close()

st.divider()

# Retention Simulator
st.markdown('<div class="section-label">Retention Simulator</div>',
            unsafe_allow_html=True)
st.markdown(
    "<p style='font-size:13px;color:#6b7280;margin-bottom:1.5rem;'>"
    "Simulate how different retention strategies would affect "
    "this customer's churn probability.</p>",
    unsafe_allow_html=True)

col_a, col_b, col_c = st.columns(3)

with col_a:
    sim = row.copy()
    sim['Contract'] = 1
    sim_prob = model.predict_proba(sim)[0][1]
    delta = prob - sim_prob
    st.metric("Annual Contract Upgrade",
              f"{sim_prob*100:.1f}%",
              delta=f"-{delta*100:.1f}% risk reduction",
              delta_color="inverse")
    st.caption("Offer a one-year contract with first month free")

with col_b:
    sim2 = row.copy()
    sim2['TechSupport'] = 1
    sim2['OnlineSecurity'] = 1
    sim2_prob = model.predict_proba(sim2)[0][1]
    delta2 = prob - sim2_prob
    st.metric("Security + Support Bundle",
              f"{sim2_prob*100:.1f}%",
              delta=f"-{delta2*100:.1f}% risk reduction",
              delta_color="inverse")
    st.caption("Add tech support and online security at no extra cost")

with col_c:
    sim3 = row.copy()
    sim3['MonthlyCharges'] = monthly_charges * 0.8
    sim3_prob = model.predict_proba(sim3)[0][1]
    delta3 = prob - sim3_prob
    st.metric("Loyalty Discount (20%)",
              f"{sim3_prob*100:.1f}%",
              delta=f"-{delta3*100:.1f}% risk reduction",
              delta_color="inverse")
    st.caption("Apply a 20% loyalty discount to monthly charges")

st.divider()

st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center;">
    <div style="font-size:11px;color:#9ca3af;">
        ChurnSense v1.0 &nbsp;|&nbsp; Random Forest + SHAP 
        &nbsp;|&nbsp; Telco Dataset &nbsp;|&nbsp; AUC 0.823
    </div>
    <div style="font-size:11px;color:#9ca3af;">
        Built by [Your Name]
    </div>
</div>
""", unsafe_allow_html=True)