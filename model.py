import torch
import torch.nn as nn
import torch.nn.functional as F


class DiseaseRiskNet(nn.Module):
    """
    Multi-task Neural Network for predicting risk of multiple diseases simultaneously.
    Uses shared lower layers + task-specific heads for Diabetes, Heart Disease, Hypertension.
    """

    def __init__(self, input_dim: int, dropout_rate: float = 0.3):
        super(DiseaseRiskNet, self).__init__()

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2),
        )

        # Task-specific heads
        self.diabetes_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.heart_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.hypertension_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        shared_features = self.shared(x)
        return {
            "diabetes": self.diabetes_head(shared_features).squeeze(-1),
            "heart_disease": self.heart_head(shared_features).squeeze(-1),
            "hypertension": self.hypertension_head(shared_features).squeeze(-1),
        }

    def get_shared_features(self, x):
        """Extract shared embedding for downstream explainability."""
        return self.shared(x)


class FocalLoss(nn.Module):
    """Focal Loss to handle class imbalance in medical datasets."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds, targets):
        bce = F.binary_cross_entropy(preds, targets, reduction='none')
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()
