"""
app.py — Disease Risk Predictor + Lifestyle Recommender
Streamlit frontend with ensemble ML (Neural Net + XGBoost) + SHAP explainability
"""

import streamlit as st
import numpy as np
import pandas as pd
import torch
import pickle
import json
import os
import plotly.graph_objects as go
import plotly.express as px
import shap
import warnings
warnings.filterwarnings("ignore")

from model import DiseaseRiskNet
from recommender import get_recommendations, risk_level, risk_color

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedRisk AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 50%, #0ea5e9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.subtitle {
    color: #64748b;
    font-size: 1.1rem;
    font-weight: 300;
    margin-top: 0;
}

.risk-card {
    background: white;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.07);
    border: 1px solid #e2e8f0;
    text-align: center;
    margin-bottom: 16px;
}

.risk-card h3 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.1rem;
    color: #334155;
    margin-bottom: 8px;
}

.risk-percent {
    font-size: 2.8rem;
    font-weight: 600;
    line-height: 1;
}

.risk-label {
    font-size: 0.85rem;
    font-weight: 500;
    padding: 4px 12px;
    border-radius: 20px;
    display: inline-block;
    margin-top: 8px;
}

.rec-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    border-left: 4px solid #2563eb;
    margin-bottom: 12px;
}

.rec-card.high { border-left-color: #ef4444; }
.rec-card.medium { border-left-color: #f97316; }
.rec-card.low { border-left-color: #22c55e; }

.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #1e293b;
    margin: 32px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e2e8f0;
}

.disclaimer {
    background: #fef3c7;
    border: 1px solid #fcd34d;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.82rem;
    color: #92400e;
    margin-top: 24px;
}

.stSlider > div > div { background: #e2e8f0 !important; }

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: #f8fafc;
}

.sidebar-section {
    background: white;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    border: 1px solid #e2e8f0;
}

.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "saved_models"

FEATURE_COLS = [
    "age", "bmi", "glucose", "blood_pressure", "cholesterol",
    "insulin", "skin_thickness", "smoking", "physical_activity",
    "alcohol", "family_history_diabetes", "family_history_heart",
    "stress_level", "sleep_hours", "gender"
]

FEATURE_LABELS = {
    "age": "Age",
    "bmi": "BMI",
    "glucose": "Fasting Glucose (mg/dL)",
    "blood_pressure": "Diastolic BP (mmHg)",
    "cholesterol": "Total Cholesterol (mg/dL)",
    "insulin": "Insulin (μU/mL)",
    "skin_thickness": "Skin Thickness (mm)",
    "smoking": "Smoker",
    "physical_activity": "Physically Active",
    "alcohol": "Regular Alcohol Use",
    "family_history_diabetes": "Family History: Diabetes",
    "family_history_heart": "Family History: Heart Disease",
    "stress_level": "Stress Level (1–10)",
    "sleep_hours": "Avg Sleep (hours/night)",
    "gender": "Biological Sex (Male=1)"
}


# ─── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    if not os.path.exists(f"{MODEL_DIR}/best_neural_net.pt"):
        return None, None, None

    with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    nn_model = DiseaseRiskNet(input_dim=len(FEATURE_COLS)).to(DEVICE)
    nn_model.load_state_dict(torch.load(f"{MODEL_DIR}/best_neural_net.pt", map_location=DEVICE))
    nn_model.eval()

    with open(f"{MODEL_DIR}/xgb_models.pkl", "rb") as f:
        xgb_models = pickle.load(f)

    return scaler, nn_model, xgb_models


# ─── Predict ───────────────────────────────────────────────────────────────────
def predict(patient_features: dict, scaler, nn_model, xgb_models):
    X = np.array([[patient_features[f] for f in FEATURE_COLS]])
    X_scaled = scaler.transform(X)

    X_t = torch.FloatTensor(X_scaled).to(DEVICE)
    with torch.no_grad():
        nn_preds = nn_model(X_t)

    scores = {}
    targets = ["diabetes", "heart_disease", "hypertension"]
    for target in targets:
        nn_p = nn_preds[target].cpu().numpy()[0]
        xgb_p = xgb_models[target].predict_proba(X_scaled)[0][1]
        scores[target] = float(0.5 * nn_p + 0.5 * xgb_p)

    return scores, X_scaled


# ─── SHAP Explanation ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_shap(_xgb_models, X_scaled, target="diabetes"):
    explainer = shap.TreeExplainer(_xgb_models[target])
    shap_values = explainer.shap_values(X_scaled)
    return shap_values[0]


# ─── Gauge Chart ───────────────────────────────────────────────────────────────
def make_gauge(value: float, title: str, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 28, "family": "DM Sans"}},
        title={"text": title, "font": {"size": 14, "family": "DM Serif Display", "color": "#334155"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
            "bar": {"color": color, "thickness": 0.7},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#dcfce7"},
                {"range": [35, 65], "color": "#fef9c3"},
                {"range": [65, 100], "color": "#fee2e2"},
            ],
        }
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="white",
        font={"family": "DM Sans"}
    )
    return fig


# ─── SHAP Bar Chart ────────────────────────────────────────────────────────────
def make_shap_chart(shap_vals, feature_names, title):
    df = pd.DataFrame({
        "Feature": [FEATURE_LABELS.get(f, f) for f in feature_names],
        "SHAP Value": shap_vals,
        "Abs": np.abs(shap_vals)
    }).sort_values("Abs", ascending=True).tail(10)

    colors = ["#ef4444" if v > 0 else "#22c55e" for v in df["SHAP Value"]]

    fig = go.Figure(go.Bar(
        x=df["SHAP Value"],
        y=df["Feature"],
        orientation='h',
        marker_color=colors,
        text=[f"{v:+.3f}" for v in df["SHAP Value"]],
        textposition="outside",
    ))
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "family": "DM Serif Display"}},
        height=350,
        margin=dict(l=10, r=60, t=50, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f1f5f9", zeroline=True, zerolinecolor="#94a3b8"),
        yaxis=dict(showgrid=False),
        font={"family": "DM Sans", "size": 12}
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div style="padding: 24px 0 8px 0;">
    <p class="main-title">MedRisk AI</p>
    <p class="subtitle">Multi-disease Risk Prediction & Personalised Lifestyle Recommendations · Powered by Neural Net + XGBoost Ensemble</p>
</div>
""", unsafe_allow_html=True)

scaler, nn_model, xgb_models = load_models()

models_ready = scaler is not None

if not models_ready:
    st.warning("⚠️ Models not found. Please run `python train.py` first to train and save the models.")
    st.code("python train.py", language="bash")
    st.stop()

# ─── Sidebar: Patient Input ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Patient Profile")
    st.markdown("Enter health metrics to assess disease risk.")

    with st.expander("📋 Demographics", expanded=True):
        age = st.slider("Age", 18, 90, 45)
        gender = st.radio("Biological Sex", ["Female", "Male"], horizontal=True)
        gender_val = 1.0 if gender == "Male" else 0.0

    with st.expander("📊 Biometrics", expanded=True):
        bmi = st.slider("BMI", 15.0, 55.0, 26.5, 0.1)
        blood_pressure = st.slider("Diastolic BP (mmHg)", 50, 130, 82)
        glucose = st.slider("Fasting Glucose (mg/dL)", 60, 300, 105)
        cholesterol = st.slider("Total Cholesterol (mg/dL)", 100, 400, 195)
        insulin = st.slider("Insulin (μU/mL)", 0, 400, 79)
        skin_thickness = st.slider("Skin Thickness (mm)", 0, 60, 20)

    with st.expander("🏃 Lifestyle", expanded=True):
        smoking = st.checkbox("Current Smoker")
        physical_activity = st.checkbox("Physically Active (≥150 min/week)", value=True)
        alcohol = st.checkbox("Regular Alcohol Consumption")
        stress_level = st.slider("Stress Level", 1, 10, 4)
        sleep_hours = st.slider("Sleep (hours/night)", 3.0, 12.0, 7.0, 0.5)

    with st.expander("🧬 Family History", expanded=False):
        fh_diabetes = st.checkbox("Diabetes in immediate family")
        fh_heart = st.checkbox("Heart disease in immediate family")

    analyze_btn = st.button("🔍 Analyse Risk", type="primary", use_container_width=True)

# ─── Build patient dict ─────────────────────────────────────────────────────────
patient = {
    "age": float(age),
    "bmi": float(bmi),
    "glucose": float(glucose),
    "blood_pressure": float(blood_pressure),
    "cholesterol": float(cholesterol),
    "insulin": float(insulin),
    "skin_thickness": float(skin_thickness),
    "smoking": float(smoking),
    "physical_activity": float(physical_activity),
    "alcohol": float(alcohol),
    "family_history_diabetes": float(fh_diabetes),
    "family_history_heart": float(fh_heart),
    "stress_level": float(stress_level),
    "sleep_hours": float(sleep_hours),
    "gender": gender_val,
}

# ─── Run Analysis ───────────────────────────────────────────────────────────────
if analyze_btn or True:  # Auto-run on load for demo
    scores, X_scaled = predict(patient, scaler, nn_model, xgb_models)

    # ── Risk Score Cards ──
    st.markdown('<p class="section-header">📊 Disease Risk Scores</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    disease_map = {
        "diabetes": ("🩸 Diabetes", col1),
        "heart_disease": ("❤️ Heart Disease", col2),
        "hypertension": ("💉 Hypertension", col3),
    }

    for key, (label, col) in disease_map.items():
        score = scores[key]
        level = risk_level(score)
        color = risk_color(score)
        bg = {"High": "#fef2f2", "Moderate": "#fff7ed", "Low": "#f0fdf4"}[level]
        with col:
            fig = make_gauge(score, label, color)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                f'<div style="text-align:center;"><span class="badge" style="background:{bg};color:{color};border:1px solid {color};">{level} Risk</span></div>',
                unsafe_allow_html=True
            )

    # ── Overall Risk Summary ──
    avg_score = np.mean(list(scores.values()))
    highest_disease = max(scores, key=scores.get).replace("_", " ").title()
    highest_score = max(scores.values())

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1e3a5f,#2563eb);border-radius:16px;padding:24px;color:white;margin:16px 0;">
        <h3 style="margin:0;font-family:'DM Serif Display',serif;font-size:1.3rem;">Overall Health Risk Summary</h3>
        <p style="margin:8px 0 0 0;opacity:0.85;font-size:0.95rem;">
            Your highest risk is <strong>{highest_disease}</strong> at <strong>{highest_score*100:.1f}%</strong>.
            Average across all three diseases: <strong>{avg_score*100:.1f}%</strong>.
            {'⚠️ Immediate lifestyle changes are strongly recommended.' if avg_score >= 0.5 else '✅ Your overall risk is manageable — focus on preventive habits.'}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── SHAP Explainability ──
    st.markdown('<p class="section-header">🔬 AI Explainability (SHAP)</p>', unsafe_allow_html=True)
    st.caption("What features are driving your risk predictions? Red = increases risk, Green = decreases risk.")

    shap_tabs = st.tabs(["🩸 Diabetes", "❤️ Heart Disease", "💉 Hypertension"])
    shap_targets = ["diabetes", "heart_disease", "hypertension"]

    for tab, target in zip(shap_tabs, shap_targets):
        with tab:
            try:
                shap_vals = compute_shap(xgb_models, X_scaled, target)
                fig = make_shap_chart(shap_vals, FEATURE_COLS, f"Feature Impact on {target.replace('_', ' ').title()} Risk")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            except Exception as e:
                st.error(f"SHAP computation failed: {e}")

    # ── Recommendations ──
    st.markdown('<p class="section-header">💡 Personalised Lifestyle Recommendations</p>', unsafe_allow_html=True)
    st.caption("Ranked by clinical impact on your specific risk profile.")

    recs = get_recommendations(patient, scores)

    if not recs:
        st.success("🎉 Your profile looks excellent! No specific interventions are flagged. Keep up the healthy lifestyle.")
    else:
        impact_filter = st.multiselect(
            "Filter by impact level:",
            ["High", "Medium", "Low"],
            default=["High", "Medium"],
            key="impact_filter"
        )

        filtered_recs = [r for r in recs if r.impact in impact_filter]

        for rec in filtered_recs:
            impact_colors = {"High": "#ef4444", "Medium": "#f97316", "Low": "#22c55e"}
            c = impact_colors[rec.impact]
            diseases_str = " · ".join(rec.diseases)
            st.markdown(f"""
            <div style="background:white;border-radius:12px;padding:20px;box-shadow:0 2px 12px rgba(0,0,0,0.06);
                        border-left:4px solid {c};margin-bottom:12px;">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;">
                    <div style="flex:1;">
                        <div style="font-size:0.75rem;color:#64748b;font-weight:500;letter-spacing:0.05em;margin-bottom:4px;">
                            {rec.icon} {rec.category.upper()} &nbsp;·&nbsp; {diseases_str}
                        </div>
                        <div style="font-size:1rem;font-weight:600;color:#1e293b;margin-bottom:6px;">{rec.action}</div>
                        <div style="font-size:0.87rem;color:#475569;line-height:1.5;">{rec.detail}</div>
                    </div>
                    <div style="text-align:right;min-width:80px;">
                        <span style="background:{c}18;color:{c};border:1px solid {c}40;
                                     padding:4px 12px;border-radius:20px;font-size:0.78rem;font-weight:600;">
                            {rec.impact} Impact
                        </span>
                        <div style="font-size:0.75rem;color:#94a3b8;margin-top:6px;">
                            Score: {rec.impact_score:.2f}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Patient Summary Table ──
    with st.expander("📋 View Full Patient Metrics", expanded=False):
        metrics_df = pd.DataFrame({
            "Metric": [FEATURE_LABELS.get(k, k) for k in patient.keys()],
            "Value": [
                f"{v:.1f}" if isinstance(v, float) and v not in [0.0, 1.0]
                else ("Yes" if v == 1.0 else ("No" if v == 0.0 else f"{v}"))
                for v in patient.values()
            ]
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # ── Disclaimer ──
    st.markdown("""
    <div class="disclaimer">
        <strong>⚕️ Medical Disclaimer:</strong> MedRisk AI is a research prototype for educational purposes only.
        Predictions are based on statistical models and do NOT constitute medical advice. Always consult a qualified
        healthcare professional for diagnosis, treatment, or any health-related decisions.
    </div>
    """, unsafe_allow_html=True)
