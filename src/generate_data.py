"""
generate_data.py

Simulates user-level data for an A/B test of a redesigned one-page checkout
(treatment) against the existing multi-step checkout (control).

Design intent (so the "findings" later are genuine, not just asserted):
  - Randomization is a clean coin flip — covariates (device, visitor type,
    traffic source) are independent of arm, by construction, so the balance
    check should pass.
  - The treatment effect on conversion is real but heterogeneous: biggest
    on mobile (where a one-page flow removes the most friction), smaller on
    desktop, smallest on tablet.
  - The treatment has NO effect on order value — a streamlined checkout
    changes whether someone buys, not how much they buy. This is checked,
    not assumed, in the analysis script.

Run:
    python src/generate_data.py
Output:
    data/experiment_data.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 2024
N_PER_ARM = 12_000

DEVICE_PROBS = {"mobile": 0.58, "desktop": 0.35, "tablet": 0.07}
TRAFFIC_PROBS = {"organic": 0.35, "paid": 0.30, "direct": 0.20, "social": 0.15}

BASE_CONVERSION = 0.080
DEVICE_BASE_ADJ = {"mobile": 0.000, "desktop": 0.010, "tablet": -0.005}
RETURNING_ADJ = 0.015
TRAFFIC_ADJ = {"organic": -0.002, "paid": 0.000, "direct": 0.010, "social": -0.015}

# Relative lift from the treatment, by device — the heterogeneity story.
DEVICE_LIFT = {"mobile": 0.25, "desktop": 0.08, "tablet": 0.10}

# Order value (only observed if converted) — same distribution in both arms.
AOV_LOG_MEAN = {"mobile": np.log(76), "desktop": np.log(98), "tablet": np.log(81)}
AOV_LOG_SIGMA = 0.45


def generate(n_per_arm: int = N_PER_ARM, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_arm * 2

    arm = rng.choice(["control", "treatment"], size=n)
    device = rng.choice(list(DEVICE_PROBS), size=n, p=list(DEVICE_PROBS.values()))
    traffic = rng.choice(list(TRAFFIC_PROBS), size=n, p=list(TRAFFIC_PROBS.values()))
    returning = rng.random(n) < 0.38  # ~38% returning visitors
    day = rng.integers(1, 15, size=n)  # 14-day experiment window

    base_p = np.full(n, BASE_CONVERSION)
    base_p += np.array([DEVICE_BASE_ADJ[d] for d in device])
    base_p += np.where(returning, RETURNING_ADJ, 0.0)
    base_p += np.array([TRAFFIC_ADJ[t] for t in traffic])

    lift = np.array([DEVICE_LIFT[d] for d in device])
    p_convert = np.where(arm == "treatment", base_p * (1 + lift), base_p)
    p_convert = np.clip(p_convert, 0.01, 0.95)

    converted = rng.random(n) < p_convert

    log_mean = np.array([AOV_LOG_MEAN[d] for d in device])
    order_value = np.where(
        converted,
        np.exp(rng.normal(log_mean, AOV_LOG_SIGMA, size=n)),
        0.0,
    )

    df = pd.DataFrame(
        {
            "visitor_id": [f"V{str(i).zfill(6)}" for i in range(1, n + 1)],
            "arm": arm,
            "day": day,
            "device_type": device,
            "traffic_source": traffic,
            "returning_visitor": returning,
            "converted": converted,
            "order_value": order_value.round(2),
        }
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle rows


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/experiment_data.csv", index=False)
    print(f"Wrote {len(df)} rows to data/experiment_data.csv")
    print(df.groupby("arm")["converted"].mean())
    print(f"\nN per arm:\n{df['arm'].value_counts()}")
