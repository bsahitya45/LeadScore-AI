import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LeadScore AI", page_icon="🎯", layout="wide")
API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.title("🎯 LeadScore AI")
st.caption("Prioritize coaching institute enquiries using a machine-learning conversion score.")
with st.sidebar:
    st.header("New enquiry")
    course = st.selectbox("Course", ["JEE", "NEET", "Foundation", "UPSC", "Banking"])
    source = st.selectbox("Enquiry source", ["Instagram", "Walk-in", "Referral", "Website", "Google Ads", "Education Fair"])
    response_time = st.number_input("Response time (hours)", min_value=0.0, max_value=720.0, value=2.0, step=.5)
    followups = st.number_input("Number of follow-ups", min_value=0, max_value=50, value=2)
    location = st.selectbox("Location", ["Metro", "Tier 2", "Tier 3", "Rural"])
    demo = st.selectbox("Demo attended?", ["Yes", "No"])
    budget = st.selectbox("Budget fit", ["Good", "Moderate", "Concern"])
    urgency = st.selectbox("Admission urgency", ["High", "Medium", "Low"])
    submitted = st.button("Score this enquiry", type="primary", use_container_width=True)

if submitted:
    payload = {
        "course": course, "source": source, "response_time_hours": response_time,
        "followups": int(followups), "location": location,
        "demo_attended": 1 if demo == "Yes" else 0,
        "budget_fit": budget, "urgency": urgency
    }
    try:
        response = requests.post(f"{API_URL}/score", json=payload, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.session_state["last_result"] = result
    except requests.RequestException as exc:
        st.error(f"Could not reach the API at {API_URL}. Start FastAPI first. Details: {exc}")

result = st.session_state.get("last_result")
if result:
    a, b, c = st.columns(3)
    a.metric("Lead score", f'{result["score"]}/100', result["score_band"])
    b.metric("Conversion probability", f'{result["conversion_probability"]:.1%}')
    c.metric("Suggested next action", result["suggested_action"])
    st.subheader("Top reasons behind this score")
    for item in result["reasons"]:
        st.write(("🟢 " if item["direction"] == "supports" else "🟠 ") + item["reason"])
else:
    st.info("Enter an enquiry in the sidebar and select **Score this enquiry**.")
st.divider()
st.subheader("How to interpret scores")
st.write("- **70–100:** High priority — call today.")
st.write("- **40–69:** Medium priority — send fee details.")
st.write("- **0–39:** Low priority — follow up in 3 days.")
st.caption("Scores are model estimates trained on synthetic data, not guarantees of admission.")
