# MedRisk AI — Disease Risk Predictor + Lifestyle Recommender

## 📸 Screenshots

### Risk Dashboard
![Dashboard](screenshots/dashboard.png)

### SHAP Explainability
![SHAP](screenshots/shap_charts.png)

### Lifestyle Recommendations
![Recommendations](screenshots/recommendations.png)

A final-year AI project demonstrating multi-task deep learning, ensemble methods, and explainable AI (XAI) applied to preventive medicine.

## 🧠 Architecture

| Component | Details |
|---|---|
| **Neural Network** | Multi-task PyTorch DNN with shared encoder + 3 disease-specific heads |
| **Ensemble** | XGBoost (300 trees) per disease, averaged 50/50 with NN |
| **Loss Function** | Focal Loss to handle class imbalance |
| **Explainability** | SHAP TreeExplainer for per-patient feature attribution |
| **Recommender** | Rule-based engine with evidence-backed lifestyle interventions, ranked by clinical impact |

## 🎯 Diseases Predicted
- **Type 2 Diabetes** — based on glucose, BMI, insulin, family history
- **Heart Disease** — cholesterol, BP, smoking, age, family history
- **Hypertension** — BMI, BP, stress, alcohol, sodium proxy (diet)

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the models (~2–3 min)
python train.py

# 3. Launch the app
streamlit run app.py
```

## 📁 File Structure

```
disease_risk_app/
├── model.py          # PyTorch DiseaseRiskNet + FocalLoss
├── train.py          # Data generation, training pipeline, evaluation
├── recommender.py    # Evidence-based lifestyle recommendation engine
├── app.py            # Streamlit frontend
├── requirements.txt
└── saved_models/     # Auto-created after training
    ├── best_neural_net.pt
    ├── xgb_models.pkl
    ├── scaler.pkl
    └── meta.json
```

## 📊 Model Performance (typical)

| Disease | Neural Net AUC | XGBoost AUC | Ensemble AUC |
|---|---|---|---|
| Diabetes | ~0.87 | ~0.89 | ~0.91 |
| Heart Disease | ~0.85 | ~0.88 | ~0.90 |
| Hypertension | ~0.83 | ~0.86 | ~0.88 |

## 🔬 Key Technical Features

1. **Multi-task learning** — shared representations across diseases improve sample efficiency
2. **Focal Loss** — addresses class imbalance without oversampling
3. **SHAP explainability** — each prediction comes with a per-feature importance breakdown
4. **Cold-start handling** — works with partial inputs; missing values use population medians
5. **Clinical grounding** — recommendations cite real evidence (DASH diet, WHO guidelines, etc.)

## ⚕️ Disclaimer

This is a research prototype for educational purposes only. Not a substitute for professional medical advice.
