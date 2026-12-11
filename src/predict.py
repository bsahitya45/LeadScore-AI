"""Prediction and model-based local explanations."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "lead_scoring_model.joblib"

def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.generate_data && python -m src.train")
    return joblib.load(MODEL_PATH)

def explain_prediction(artifact, row: dict, top_n: int = 3):
    """Aggregate logistic-regression contributions by original input field."""
    pipeline = artifact["pipeline"]
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    frame = pd.DataFrame([{k: row.get(k) for k in artifact["features"]}])
    transformed = pre.transform(frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)[0]
    names = pre.get_feature_names_out()
    coefficients = clf.coef_[0]
    # Contribution relative to the model's zero point; grouped by source feature.
    grouped = {}
    for name, value, coef in zip(names, transformed, coefficients):
        raw_name = name.split("__", 1)[-1]
        if raw_name.startswith("course_"): group = "course"
        elif raw_name.startswith("source_"): group = "source"
        elif raw_name.startswith("location_"): group = "location"
        elif raw_name.startswith("budget_fit_"): group = "budget_fit"
        elif raw_name.startswith("urgency_"): group = "urgency"
        else: group = raw_name
        grouped[group] = grouped.get(group, 0.0) + float(value * coef)

    descriptions = {
        "response_time_hours": ("Response speed", f"Response time was {row.get('response_time_hours')} hours"),
        "followups": ("Follow-up engagement", f"There have been {row.get('followups')} follow-ups"),
        "demo_attended": ("Demo attendance", "The student attended a demo" if row.get("demo_attended") else "No demo has been attended"),
        "course": ("Course interest", f"Selected course: {row.get('course')}"),
        "source": ("Enquiry source", f"Enquiry came from {row.get('source')}"),
        "location": ("Location", f"Location segment: {row.get('location')}"),
        "budget_fit": ("Budget fit", f"Budget fit is {row.get('budget_fit')}"),
        "urgency": ("Admission urgency", f"Stated urgency is {row.get('urgency')}"),
    }
    ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)
    reasons = []
    for feature, contribution in ranked:
        if feature not in descriptions: continue
        label, detail = descriptions[feature]
        direction = "supports" if contribution > 0 else "reduces"
        reasons.append({"feature": feature, "impact": round(contribution, 3), "direction": direction, "reason": f"{label}: {detail} ({direction} the predicted likelihood)."})
        if len(reasons) == top_n: break
    return reasons

def score_enquiry(enquiry: dict):
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    row = {k: enquiry[k] for k in artifact["features"]}
    probability = float(pipeline.predict_proba(pd.DataFrame([row]))[0, 1])
    score = int(round(probability * 100))
    if score >= 70:
        action = "Call today"
    elif score >= 40:
        action = "Send fee details"
    else:
        action = "Follow up in 3 days"
    return {
        "score": score,
        "conversion_probability": round(probability, 4),
        "reasons": explain_prediction(artifact, row),
        "suggested_action": action,
        "score_band": "High" if score >= 70 else "Medium" if score >= 40 else "Low"
    }
