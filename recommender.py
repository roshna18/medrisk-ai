"""
recommender.py — Personalized Lifestyle Recommendation Engine
Uses risk scores + patient profile to generate ranked, evidence-based interventions.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Recommendation:
    category: str
    action: str
    impact: str          # "High" / "Medium" / "Low"
    impact_score: float  # 0–1
    diseases: List[str]
    icon: str
    detail: str


# ─── Recommendation Rules ───────────────────────────────────────────────────────
# Each rule: (condition_fn, recommendation)
RECOMMENDATION_RULES = [
    # ── Weight / BMI
    {
        "condition": lambda p: p["bmi"] >= 30,
        "rec": Recommendation(
            category="Weight Management",
            action="Reduce BMI through caloric deficit (500 kcal/day)",
            impact="High",
            impact_score=0.90,
            diseases=["Diabetes", "Heart Disease", "Hypertension"],
            icon="⚖️",
            detail="Losing 5–10% of body weight significantly reduces insulin resistance, blood pressure, and LDL cholesterol. Target a BMI below 25."
        )
    },
    {
        "condition": lambda p: 25 <= p["bmi"] < 30,
        "rec": Recommendation(
            category="Weight Management",
            action="Move toward healthy BMI (target < 25)",
            impact="Medium",
            impact_score=0.65,
            diseases=["Diabetes", "Hypertension"],
            icon="⚖️",
            detail="You are in the overweight range. Modest weight loss of 3–5 kg can meaningfully lower your metabolic disease risk."
        )
    },

    # ── Physical Activity
    {
        "condition": lambda p: p["physical_activity"] == 0,
        "rec": Recommendation(
            category="Physical Activity",
            action="Start 150 min/week moderate aerobic exercise (WHO guideline)",
            impact="High",
            impact_score=0.88,
            diseases=["Diabetes", "Heart Disease", "Hypertension"],
            icon="🏃",
            detail="Regular aerobic exercise improves insulin sensitivity by 20–30%, reduces systolic BP by 4–9 mmHg, and cuts cardiovascular event risk by 35%."
        )
    },
    {
        "condition": lambda p: p["physical_activity"] == 1,
        "rec": Recommendation(
            category="Physical Activity",
            action="Add strength training 2x/week to existing cardio routine",
            impact="Medium",
            impact_score=0.55,
            diseases=["Diabetes", "Heart Disease"],
            icon="💪",
            detail="Resistance training builds lean muscle mass, which increases your resting metabolic rate and improves glucose uptake independent of cardio."
        )
    },

    # ── Smoking
    {
        "condition": lambda p: p["smoking"] == 1,
        "rec": Recommendation(
            category="Smoking Cessation",
            action="Quit smoking — single highest-impact intervention",
            impact="High",
            impact_score=0.95,
            diseases=["Heart Disease", "Hypertension"],
            icon="🚭",
            detail="Smoking cessation reduces heart disease risk by 50% within 1 year and normalizes blood pressure within weeks. Consider NRT or varenicline with GP support."
        )
    },

    # ── Glucose / Diet
    {
        "condition": lambda p: p["glucose"] >= 140,
        "rec": Recommendation(
            category="Diet & Blood Sugar",
            action="Adopt low-glycaemic index diet; eliminate refined carbs & sugars",
            impact="High",
            impact_score=0.85,
            diseases=["Diabetes"],
            icon="🥦",
            detail="High post-meal glucose spikes (>140 mg/dL) accelerate beta-cell damage. A low-GI diet (whole grains, legumes, vegetables) can reduce HbA1c by 0.5–1.0%."
        )
    },
    {
        "condition": lambda p: 100 <= p["glucose"] < 140,
        "rec": Recommendation(
            category="Diet & Blood Sugar",
            action="Reduce sugar intake and monitor fasting glucose quarterly",
            impact="Medium",
            impact_score=0.60,
            diseases=["Diabetes"],
            icon="🥦",
            detail="Pre-diabetic glucose levels (100–125 mg/dL) are reversible with dietary changes. Focus on fiber-rich foods that slow glucose absorption."
        )
    },

    # ── Blood Pressure
    {
        "condition": lambda p: p["blood_pressure"] >= 90,
        "rec": Recommendation(
            category="Blood Pressure",
            action="Follow DASH diet: reduce sodium to <2.3g/day, increase potassium",
            impact="High",
            impact_score=0.82,
            diseases=["Hypertension", "Heart Disease"],
            icon="❤️",
            detail="The DASH diet reduces systolic BP by 8–14 mmHg — comparable to first-line antihypertensive medication. Rich in fruits, vegetables, low-fat dairy."
        )
    },

    # ── Cholesterol
    {
        "condition": lambda p: p["cholesterol"] >= 240,
        "rec": Recommendation(
            category="Cholesterol",
            action="Reduce saturated fat; add omega-3s and soluble fiber (oats, flaxseed)",
            impact="High",
            impact_score=0.78,
            diseases=["Heart Disease"],
            icon="🫀",
            detail="Soluble fiber binds cholesterol in the gut, reducing LDL by 5–10%. Omega-3 fatty acids (2–4g/day) lower triglycerides by up to 30%."
        )
    },

    # ── Alcohol
    {
        "condition": lambda p: p["alcohol"] == 1,
        "rec": Recommendation(
            category="Alcohol",
            action="Limit alcohol to ≤1 unit/day (women) or ≤2 units/day (men)",
            impact="Medium",
            impact_score=0.58,
            diseases=["Hypertension", "Heart Disease"],
            icon="🍷",
            detail="Excess alcohol raises blood pressure and contributes to weight gain. Reducing intake can lower systolic BP by 2–4 mmHg."
        )
    },

    # ── Sleep
    {
        "condition": lambda p: p["sleep_hours"] < 6,
        "rec": Recommendation(
            category="Sleep",
            action="Prioritize 7–9 hours of sleep per night",
            impact="Medium",
            impact_score=0.62,
            diseases=["Hypertension", "Diabetes"],
            icon="😴",
            detail="Chronic sleep deprivation elevates cortisol, impairs insulin sensitivity, and raises blood pressure. Even one extra hour per night yields measurable metabolic benefits."
        )
    },

    # ── Stress
    {
        "condition": lambda p: p["stress_level"] >= 7,
        "rec": Recommendation(
            category="Stress Management",
            action="Practice daily mindfulness or meditation (10–20 min/day)",
            impact="Medium",
            impact_score=0.55,
            diseases=["Hypertension", "Heart Disease"],
            icon="🧘",
            detail="Chronic stress elevates cortisol and adrenaline, raising blood pressure and promoting inflammation. MBSR programs show measurable BP reductions within 8 weeks."
        )
    },

    # ── Family History (awareness)
    {
        "condition": lambda p: p["family_history_diabetes"] == 1,
        "rec": Recommendation(
            category="Screening",
            action="Screen for diabetes annually (HbA1c + fasting glucose)",
            impact="Medium",
            impact_score=0.50,
            diseases=["Diabetes"],
            icon="🩺",
            detail="First-degree family history doubles your diabetes risk. Early detection (pre-diabetes stage) allows full reversal through lifestyle intervention."
        )
    },
    {
        "condition": lambda p: p["family_history_heart"] == 1,
        "rec": Recommendation(
            category="Screening",
            action="Request cardiac risk assessment & lipid panel every 2 years",
            impact="Medium",
            impact_score=0.50,
            diseases=["Heart Disease"],
            icon="🩺",
            detail="Family history of coronary artery disease increases your risk by 40–60%. A calcium score CT scan can detect subclinical atherosclerosis early."
        )
    },
]


def get_recommendations(patient: Dict, risk_scores: Dict[str, float]) -> List[Recommendation]:
    """
    Given patient features and predicted risk scores,
    return ranked list of personalised lifestyle recommendations.
    """
    recs = []
    for rule in RECOMMENDATION_RULES:
        try:
            if rule["condition"](patient):
                recs.append(rule["rec"])
        except Exception:
            continue

    # Boost impact_score by how high risk scores are
    boosted = []
    for rec in recs:
        boost = 0
        for disease in rec.diseases:
            key = disease.lower().replace(" ", "_")
            if key in risk_scores:
                boost += risk_scores[key] * 0.1
        rec_copy = Recommendation(
            category=rec.category,
            action=rec.action,
            impact=rec.impact,
            impact_score=min(1.0, rec.impact_score + boost),
            diseases=rec.diseases,
            icon=rec.icon,
            detail=rec.detail
        )
        boosted.append(rec_copy)

    # Sort: High impact first, then by score
    order = {"High": 0, "Medium": 1, "Low": 2}
    boosted.sort(key=lambda r: (order[r.impact], -r.impact_score))

    return boosted


def risk_level(score: float) -> str:
    if score >= 0.65:
        return "High"
    elif score >= 0.35:
        return "Moderate"
    else:
        return "Low"


def risk_color(score: float) -> str:
    if score >= 0.65:
        return "#ef4444"
    elif score >= 0.35:
        return "#f97316"
    else:
        return "#22c55e"
