# LeadScore AI — Coaching Institute Enquiry Scoring

An end-to-end machine learning prototype that estimates the likelihood that a coaching-institute enquiry will join. It assigns a score from 0–100, explains the strongest contributing signals, and recommends a next action for the admissions team.

## Features

- Reproducible synthetic dataset containing 2,000 enquiries.
- Logistic Regression pipeline with numeric scaling and categorical one-hot encoding.
- Probability-based lead score from 0 to 100.
- Three model-based explanations for each enquiry.
- FastAPI `/score` endpoint with input validation and Swagger documentation.
- Streamlit dashboard for entering and scoring enquiries.
- Evaluation metrics and 20 sample test cases.
- Automated API tests using Pytest.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- Streamlit
- Pytest

## Quick Start

Python 3.10 or newer is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/bsahitya45/LeadScore-AI.git
cd LeadScore-AI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate data and train the model

```bash
python -m src.generate_data
python -m src.train
```

### 5. Start the API

Open a terminal:

```bash
uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the dashboard

Open a second terminal, activate the virtual environment if necessary, and run:

```bash
streamlit run dashboard/app.py
```

Dashboard:

http://127.0.0.1:8501

### 7. Run automated tests

```bash
python -m pytest -q
```

## API Example

Endpoint:

`POST http://127.0.0.1:8000/score`

Example request:

```json
{
  "course": "JEE",
  "source": "Referral",
  "response_time_hours": 1.5,
  "followups": 3,
  "location": "Metro",
  "demo_attended": true,
  "budget_fit": "Good",
  "urgency": "High"
}
```

The response includes:

- `score`: lead score from 0 to 100.
- `conversion_probability`: estimated probability of joining.
- `reasons`: three strongest model-based signals.
- `suggested_action`: recommended admissions follow-up.
- `score_band`: High, Medium, or Low.

## Dataset and Assumptions

The dataset is entirely synthetic and reproducible using random seed 42.

It contains 2,000 enquiries with fields including course, source, response time, follow-up count, location, demo attendance, budget fit, urgency, and joining outcome.

The target is generated using a simulated probability function. Faster responses, engagement, demo attendance, budget fit, urgency, and enquiry source influence the simulated probability. Random noise prevents perfectly deterministic labels.

These are demonstration assumptions, not findings about real students or any coaching institute.

The model excludes the ID and target columns from its input features. A stratified 80/20 train/test split is used with a fixed random seed. The test set is not used to fit the model.

## Scoring and Suggested Actions

The lead score is calculated as:

`score = round(predicted_join_probability * 100)`

Suggested actions:

| Score  | Priority | Suggested action    |
| ------ | -------- | ------------------- |
| 70–100 | High     | Call today          |
| 40–69  | Medium   | Send fee details    |
| 0–39   | Low      | Follow up in 3 days |

These thresholds are prototype assumptions and should be tuned with admissions staff.

The three explanations aggregate transformed Logistic Regression coefficient contributions by original input field. They indicate model associations, not causal explanations.

## Model Evaluation

The model was evaluated on a held-out test set of 400 enquiries.

| Metric    | Result |
| --------- | -----: |
| Accuracy  | 70.00% |
| Precision | 72.16% |
| Recall    | 84.34% |
| F1 Score  | 77.78% |
| ROC-AUC   | 74.33% |

An additional set of 20 test cases is provided in `data/test_cases.csv`.

| Metric    | 20-case result |
| --------- | -------------: |
| Accuracy  |         70.00% |
| Precision |         75.00% |
| Recall    |         85.71% |
| F1 Score  |         80.00% |

The 20-case evaluation is small and should be interpreted cautiously. The 400-case held-out evaluation is the main model evaluation.

Detailed metrics and confusion matrix are available in `reports/metrics.json` and `reports/evaluation_report.md`.

## Cost Estimate

The model runs locally and makes no paid LLM or external inference API calls.

Estimated variable inference API cost: **$0 per 100 local requests**.

This excludes electricity, hardware, hosting, bandwidth, and maintenance. A deployed host may have its own charges.

## What Would Change With Real Data?

- Obtain appropriate consent and define a consistent meaning of "joined".
- Use time-based validation to reflect future enquiries.
- Check missing values, duplicates, class imbalance, and data quality.
- Discuss precision and recall trade-offs with admissions staff.
- Monitor calibration, data drift, and performance across courses and locations.
- Audit for unfair proxy effects and avoid sensitive personal attributes.
- Retrain only when enough representative new outcomes are collected.

## Limitations

The labels are synthetic and encode assumptions chosen for this prototype. Good test metrics on synthetic data do not establish real-world business performance.

The dashboard is a prototype, not a production CRM. Model explanations are coefficient-based associations, not causal claims.

## Project Structure

```text
data/       Generated synthetic CSV files and test cases
models/     Trained model artifact
src/        Data generation, training, prediction and explanation
api/        FastAPI service
dashboard/  Streamlit user interface
reports/    Evaluation metrics and report
tests/      API tests
```

## Author

Developed as an individual AI/ML engineering internship take-home project for FourArks.
