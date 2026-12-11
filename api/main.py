from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from src.predict import score_enquiry

app = FastAPI(title="LeadScore AI API", version="1.0.0", description="ML-powered coaching enquiry lead scoring.")

class Enquiry(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "course": "JEE", "source": "Referral", "response_time_hours": 1.5,
        "followups": 3, "location": "Metro", "demo_attended": 1,
        "budget_fit": "Good", "urgency": "High"
    }})
    course: Literal["JEE", "NEET", "Foundation", "UPSC", "Banking"]
    source: Literal["Instagram", "Walk-in", "Referral", "Website", "Google Ads", "Education Fair"]
    response_time_hours: float = Field(ge=0, le=720)
    followups: int = Field(ge=0, le=50)
    location: Literal["Metro", "Tier 2", "Tier 3", "Rural"]
    demo_attended: int = Field(ge=0, le=1)
    budget_fit: Literal["Good", "Moderate", "Concern"]
    urgency: Literal["High", "Medium", "Low"]

@app.get("/")
def root():
    return {"message": "LeadScore AI is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score")
def score(enquiry: Enquiry):
    try:
        result = score_enquiry(enquiry.model_dump())
        return {"enquiry": enquiry.model_dump(), **result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
