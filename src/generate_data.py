"""Generate a reproducible synthetic coaching-institute enquiry dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 2_000
COURSES = ["JEE", "NEET", "Foundation", "UPSC", "Banking"]
SOURCES = ["Instagram", "Walk-in", "Referral", "Website", "Google Ads", "Education Fair"]
LOCATIONS = ["Metro", "Tier 2", "Tier 3", "Rural"]

def generate_dataset(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    course = rng.choice(COURSES, n_rows, p=[.28, .25, .18, .14, .15])
    source = rng.choice(SOURCES, n_rows, p=[.24, .12, .18, .18, .20, .08])
    location = rng.choice(LOCATIONS, n_rows, p=[.32, .34, .24, .10])
    response_time = np.clip(rng.lognormal(mean=2.25, sigma=.85, size=n_rows), .15, 96)
    followups = np.clip(rng.poisson(2.2, n_rows), 0, 12)
    # Additional realistic signals; none directly reveals the outcome.
    demo_attended = rng.binomial(1, .38, n_rows)
    budget_fit = rng.choice(["Good", "Moderate", "Concern"], n_rows, p=[.48, .35, .17])
    urgency = rng.choice(["High", "Medium", "Low"], n_rows, p=[.30, .45, .25])

    # Synthetic conversion mechanism. Coefficients are assumptions, not learned facts.
    logit = (
        -0.50
        - .030 * response_time
        + .22 * np.minimum(followups, 6)
        + 1.05 * demo_attended
        + np.select([budget_fit == "Good", budget_fit == "Moderate"], [.75, .05], default=-.85)
        + np.select([urgency == "High", urgency == "Medium"], [.65, .12], default=-.45)
        + np.select([source == "Referral", source == "Walk-in", source == "Instagram"], [.65, .35, -.10], default=0)
        + np.select([location == "Metro", location == "Tier 2"], [.15, .05], default=-.08)
        + np.select([course == "JEE", course == "NEET", course == "UPSC"], [.12, .10, -.08], default=0)
        + rng.normal(0, .55, n_rows)
    )
    probability = 1 / (1 + np.exp(-logit))
    joined = rng.binomial(1, probability)

    return pd.DataFrame({
        "enquiry_id": [f"ENQ-{i:04d}" for i in range(1, n_rows + 1)],
        "course": course,
        "source": source,
        "response_time_hours": np.round(response_time, 2),
        "followups": followups,
        "location": location,
        "demo_attended": demo_attended,
        "budget_fit": budget_fit,
        "urgency": urgency,
        "joined": joined,
    })

if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "enquiries.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(output, index=False)
    print(f"Saved {len(df):,} rows to {output}")
    print(f"Conversion rate: {df.joined.mean():.1%}")
