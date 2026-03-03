"""
train.py — Training pipeline for Disease Risk Predictor
Uses: UCI Heart Disease + Pima Indians Diabetes datasets (synthetically extended)
Models: PyTorch Neural Net + XGBoost ensemble
"""

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
import xgboost as xgb
import pickle
import os
import json

from model import DiseaseRiskNet, FocalLoss

# ─── Config ────────────────────────────────────────────────────────────────────
SEED = 42
EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)


# ─── Synthetic Dataset Generator ───────────────────────────────────────────────
def generate_medical_dataset(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generate a realistic synthetic medical dataset based on known clinical distributions
    from CDC BRFSS, Pima Indians, and UCI Heart Disease studies.
    """
    np.random.seed(SEED)
    n = n_samples

    age = np.random.normal(50, 15, n).clip(18, 90)
    bmi = np.random.normal(27, 6, n).clip(15, 55)
    glucose = np.random.normal(110, 30, n).clip(60, 300)
    blood_pressure = np.random.normal(80, 12, n).clip(50, 130)
    cholesterol = np.random.normal(200, 40, n).clip(100, 400)
    insulin = np.random.normal(80, 50, n).clip(0, 400)
    skin_thickness = np.random.normal(20, 10, n).clip(0, 60)
    smoking = np.random.binomial(1, 0.25, n)
    physical_activity = np.random.binomial(1, 0.55, n)
    alcohol = np.random.binomial(1, 0.3, n)
    family_history_diabetes = np.random.binomial(1, 0.35, n)
    family_history_heart = np.random.binomial(1, 0.3, n)
    stress_level = np.random.randint(1, 11, n)
    sleep_hours = np.random.normal(7, 1.5, n).clip(3, 12)
    gender = np.random.binomial(1, 0.5, n)  # 0=Female, 1=Male

    # ── Diabetes risk score (logistic model approximation)
    diabetes_score = (
        0.03 * age +
        0.08 * bmi +
        0.025 * glucose +
        0.015 * insulin +
        0.4 * family_history_diabetes +
        0.3 * smoking -
        0.5 * physical_activity -
        8.0
    )
    diabetes_prob = 1 / (1 + np.exp(-diabetes_score))
    diabetes = (diabetes_prob + np.random.normal(0, 0.05, n)).clip(0, 1) > 0.5

    # ── Heart disease risk score
    heart_score = (
        0.04 * age +
        0.015 * cholesterol +
        0.02 * blood_pressure +
        0.5 * smoking +
        0.35 * family_history_heart -
        0.4 * physical_activity +
        0.2 * stress_level / 10 -
        5.5
    )
    heart_prob = 1 / (1 + np.exp(-heart_score))
    heart_disease = (heart_prob + np.random.normal(0, 0.05, n)).clip(0, 1) > 0.5

    # ── Hypertension risk score
    hyp_score = (
        0.03 * age +
        0.04 * bmi +
        0.02 * blood_pressure +
        0.3 * smoking +
        0.25 * alcohol +
        0.3 * stress_level / 10 -
        0.3 * sleep_hours / 8 -
        4.5
    )
    hyp_prob = 1 / (1 + np.exp(-hyp_score))
    hypertension = (hyp_prob + np.random.normal(0, 0.05, n)).clip(0, 1) > 0.5

    df = pd.DataFrame({
        "age": age,
        "bmi": bmi,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "insulin": insulin,
        "skin_thickness": skin_thickness,
        "smoking": smoking.astype(float),
        "physical_activity": physical_activity.astype(float),
        "alcohol": alcohol.astype(float),
        "family_history_diabetes": family_history_diabetes.astype(float),
        "family_history_heart": family_history_heart.astype(float),
        "stress_level": stress_level.astype(float),
        "sleep_hours": sleep_hours,
        "gender": gender.astype(float),
        "diabetes": diabetes.astype(int),
        "heart_disease": heart_disease.astype(int),
        "hypertension": hypertension.astype(int),
    })
    return df


FEATURE_COLS = [
    "age", "bmi", "glucose", "blood_pressure", "cholesterol",
    "insulin", "skin_thickness", "smoking", "physical_activity",
    "alcohol", "family_history_diabetes", "family_history_heart",
    "stress_level", "sleep_hours", "gender"
]

TARGET_COLS = ["diabetes", "heart_disease", "hypertension"]


# ─── Train Neural Network ───────────────────────────────────────────────────────
def train_neural_net(X_train, y_train, X_val, y_val):
    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    X_v = torch.FloatTensor(X_val).to(DEVICE)
    y_tr = {k: torch.FloatTensor(y_train[k].values).to(DEVICE) for k in TARGET_COLS}
    y_v = {k: torch.FloatTensor(y_val[k].values).to(DEVICE) for k in TARGET_COLS}

    dataset = TensorDataset(X_tr, y_tr["diabetes"], y_tr["heart_disease"], y_tr["hypertension"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = DiseaseRiskNet(input_dim=len(FEATURE_COLS)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = FocalLoss()

    best_val_auc = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in loader:
            xb, yd, yh, yhyp = batch
            optimizer.zero_grad()
            preds = model(xb)
            loss = (
                criterion(preds["diabetes"], yd) +
                criterion(preds["heart_disease"], yh) +
                criterion(preds["hypertension"], yhyp)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_preds = model(X_v)
            aucs = []
            for t in TARGET_COLS:
                auc = roc_auc_score(y_v[t].cpu().numpy(), val_preds[t].cpu().numpy())
                aucs.append(auc)
            mean_auc = np.mean(aucs)
            print(f"Epoch {epoch+1:3d} | Loss: {total_loss/len(loader):.4f} | Val AUC: {mean_auc:.4f} ({', '.join([f'{a:.3f}' for a in aucs])})")
            if mean_auc > best_val_auc:
                best_val_auc = mean_auc
                torch.save(model.state_dict(), f"{MODEL_DIR}/best_neural_net.pt")

    print(f"\n✅ Best Neural Net Val AUC: {best_val_auc:.4f}")
    model.load_state_dict(torch.load(f"{MODEL_DIR}/best_neural_net.pt", map_location=DEVICE))
    return model


# ─── Train XGBoost Ensemble ─────────────────────────────────────────────────────
def train_xgboost(X_train, y_train, X_val, y_val):
    xgb_models = {}
    for target in TARGET_COLS:
        print(f"Training XGBoost for {target}...")
        clf = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="auc",
            random_state=SEED,
            n_jobs=-1,
        )
        clf.fit(
            X_train, y_train[target],
            eval_set=[(X_val, y_val[target])],
            verbose=False,
        )
        val_auc = roc_auc_score(y_val[target], clf.predict_proba(X_val)[:, 1])
        print(f"  {target}: Val AUC = {val_auc:.4f}")
        xgb_models[target] = clf

    with open(f"{MODEL_DIR}/xgb_models.pkl", "wb") as f:
        pickle.dump(xgb_models, f)
    print("✅ XGBoost models saved.")
    return xgb_models


# ─── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Disease Risk Predictor — Training Pipeline")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    print("\n📊 Generating dataset...")
    df = generate_medical_dataset(6000)
    print(f"  Shape: {df.shape}")
    print(f"  Class balance:\n{df[TARGET_COLS].mean().round(3).to_string()}")

    X = df[FEATURE_COLS].values
    y = df[TARGET_COLS]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save feature metadata
    meta = {"features": FEATURE_COLS, "targets": TARGET_COLS}
    with open(f"{MODEL_DIR}/meta.json", "w") as f:
        json.dump(meta, f)

    print("\n🧠 Training Neural Network...")
    nn_model = train_neural_net(X_train_scaled, y_train, X_val_scaled, y_val)

    print("\n🌲 Training XGBoost Ensemble...")
    xgb_models = train_xgboost(X_train_scaled, y_train, X_val_scaled, y_val)

    # Final ensemble evaluation
    print("\n📈 Final Ensemble Evaluation:")
    nn_model.eval()
    X_v_t = torch.FloatTensor(X_val_scaled).to(DEVICE)
    with torch.no_grad():
        nn_preds = nn_model(X_v_t)

    for target in TARGET_COLS:
        nn_p = nn_preds[target].cpu().numpy()
        xgb_p = xgb_models[target].predict_proba(X_val_scaled)[:, 1]
        ensemble_p = 0.5 * nn_p + 0.5 * xgb_p
        auc = roc_auc_score(y_val[target], ensemble_p)
        print(f"  {target:20s}: Ensemble AUC = {auc:.4f}")

    print("\n✅ Training complete. Models saved to ./saved_models/")


if __name__ == "__main__":
    main()
