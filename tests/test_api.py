from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)
VALID = {
    "course": "JEE", "source": "Referral", "response_time_hours": 1.5,
    "followups": 3, "location": "Metro", "demo_attended": 1,
    "budget_fit": "Good", "urgency": "High"
}

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_score_valid_enquiry():
    response = client.post("/score", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["score"] <= 100
    assert len(body["reasons"]) == 3
    assert body["suggested_action"] in ["Call today", "Send fee details", "Follow up in 3 days"]

def test_invalid_course_rejected():
    payload = {**VALID, "course": "Unknown"}
    assert client.post("/score", json=payload).status_code == 422
