# LeadScore AI — Coaching Institute Enquiry Scoring

An end-to-end ML prototype that estimates the likelihood that a coaching-institute enquiry will join, assigns a 0–100 score, explains the strongest input signals, and recommends a next action.

## Features
- Reproducible synthetic dataset (2,000 enquiries).
- Logistic Regression pipeline with numeric scaling and categorical one-hot encoding.
- Probability-based score from 0 to 100.
- Three per-enquiry explanations based on grouped model coefficients.
- FastAPI `/score` endpoint with input validation and Swagger docs.
- Streamlit form-based demo.
- Held-out evaluation metrics and 20 sample test cases.
- Pytest API tests.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_data
python -m src.train
```

Run the API (terminal 1):

```bash
uvicorn api.main:app --reload
```

Run the dashboard (terminal 2):

```bash
streamlit run dashboard/app.py
```

Open `http://127.0.0.1:8501`. API documentation: `http://127.0.0.1:8000/docs`.

Run tests:

```bash
pytest -q
```

## API example

`POST http://127.0.0.1:8000/score`

```json
{
  "course": "JEE",
  "source": "Referral",
  "response_time_hours": 1.5,
  "followups": 3,
  "location": "Metro",
  "demo_attended": 1,
  "budget_fit": "Good",
  "urgency": "High"
}
```

The response includes `score`, `conversion_probability`, `reasons`, `suggested_action`, and `score_band`.

## Dataset generation and assumptions

The dataset is entirely synthetic and reproducible with random seed 42. The required fields are course, source, response time, follow-up count, location, and joined/not joined outcome. Additional assumed signals are demo attendance, budget fit, and admission urgency.

The target is sampled from a logistic probability function with assumed relationships: faster responses, engagement, demo attendance, good budget fit, higher urgency, and some enquiry sources increase the simulated conversion probability. Random noise prevents a perfectly deterministic label. These are design assumptions for a demonstration, not findings about real students or any institute.

The model excludes the ID and target from features. A stratified 80/20 train/test split is used with a fixed random seed. The test set is not used to fit the model. The classification threshold is 0.50.

## Scoring and explanations

`score = round(predicted_join_probability * 100)`. The suggested actions use simple operational bands: 70–100 call today, 40–69 send fee details, and 0–39 follow up in 3 days. These thresholds are prototype assumptions and should be tuned with the institute.

The three reasons aggregate each transformed feature's Logistic Regression coefficient contribution by original input field. They indicate model association relative to the model's reference point; they are not causal explanations.

## Evaluation

After running training, see `reports/metrics.json` for accuracy, precision, recall, F1, ROC-AUC, and confusion matrix. `data/test_cases.csv` contains 20 held-out examples. Report the actual generated values; do not claim a metric before running the pipeline.

## Cost estimate

The model runs locally and makes no paid LLM/API calls. Estimated variable inference API cost is **$0 per 100 requests** when run locally. This excludes the cost of a computer, electricity, hosting, bandwidth, and maintenance. A deployed host may have its own charges.

## What would change with real data

- Obtain consent and define a clear, consistent meaning of “joined”.
- Use time-based validation to reflect future enquiries.
- Check missingness, duplicates, class imbalance, and data quality.
- Review precision/recall trade-offs with admissions staff; missing a likely joiner and over-prioritizing a weak lead have different costs.
- Monitor calibration, drift, and performance across courses and locations.
- Audit for unfair proxy effects and avoid using sensitive personal attributes.
- Re-train only after enough new, representative outcomes are collected.

## Limitations

Synthetic labels encode assumptions chosen by the developer. Good test metrics on this dataset do not demonstrate real-world business performance. The dashboard is a prototype, not a production CRM. The explanations are coefficient-based associations, not causal claims.

## Project structure

```text
data/       generated CSV files
models/     trained model artifact
src/        data generation, training, prediction and explanation
api/        FastAPI service
dashboard/  Streamlit UI
reports/    evaluation metrics
tests/      API tests
```
