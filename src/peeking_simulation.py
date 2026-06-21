"""
peeking_simulation.py

Demonstrates a common but under-appreciated mistake: checking a test's
p-value every day and stopping as soon as it crosses 0.05 inflates the false
positive rate far above the nominal 5% — even when there is truly NO effect.

Method: simulate many independent A/A tests (true conversion rate identical
in both arms), accumulate daily traffic over a 14-day window, and compare
two stopping rules:
  - "Fixed horizon": look at the p-value once, after all 14 days
  - "Continuous peeking": look every day, stop and declare a win the moment
    p < 0.05 at any point

Run:
    python src/peeking_simulation.py
Output:
    figures/peeking_false_positive_rate.png
    results/peeking_results.json
"""

import json
import sys

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "src")
from stats_utils import two_proportion_ztest

sns.set_theme(style="whitegrid")

TRUE_RATE = 0.08          # identical in both arms -- there is NO real effect
DAILY_N_PER_ARM = 850     # new visitors per arm per day
N_DAYS = 14
N_TRIALS = 4000           # Monte Carlo repetitions
ALPHA = 0.05
SEED = 11


def run_simulation():
    rng = np.random.default_rng(SEED)

    # Shape: (trials, days, daily_n) — Bernoulli draws under the true null
    control = rng.random((N_TRIALS, N_DAYS, DAILY_N_PER_ARM)) < TRUE_RATE
    treatment = rng.random((N_TRIALS, N_DAYS, DAILY_N_PER_ARM)) < TRUE_RATE

    # Cumulative successes/N per day, per trial
    cum_control_success = control.sum(axis=2).cumsum(axis=1)        # (trials, days)
    cum_treatment_success = treatment.sum(axis=2).cumsum(axis=1)
    cum_n = np.arange(1, N_DAYS + 1) * DAILY_N_PER_ARM               # (days,)

    ever_significant = np.zeros(N_TRIALS, dtype=bool)
    sig_by_day = np.zeros(N_DAYS)        # cumulative false-positive rate if you stop peeking at day d

    for day in range(N_DAYS):
        n = cum_n[day]
        for trial in range(N_TRIALS):
            res = two_proportion_ztest(
                cum_control_success[trial, day], n,
                cum_treatment_success[trial, day], n,
            )
            if res.p_value < ALPHA:
                ever_significant[trial] = True
        sig_by_day[day] = ever_significant.mean()

    # Fixed-horizon: only look at the LAST day's p-value, independently
    fixed_horizon_sig = np.zeros(N_TRIALS, dtype=bool)
    n_final = cum_n[-1]
    for trial in range(N_TRIALS):
        res = two_proportion_ztest(
            cum_control_success[trial, -1], n_final,
            cum_treatment_success[trial, -1], n_final,
        )
        fixed_horizon_sig[trial] = res.p_value < ALPHA

    return sig_by_day, fixed_horizon_sig.mean(), ever_significant.mean()


def plot_results(sig_by_day, fixed_horizon_rate, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    days = np.arange(1, N_DAYS + 1)
    ax.plot(days, sig_by_day * 100, marker="o", color="#B23A48",
             label="Continuous peeking (stop at first p<0.05)")
    ax.axhline(ALPHA * 100, color="#0F8B8D", linestyle="--",
               label=f"Nominal alpha ({ALPHA:.0%}) / fixed-horizon result")
    ax.scatter([N_DAYS], [fixed_horizon_rate * 100], color="#0F8B8D", zorder=5, s=60)
    ax.set_xlabel("Day the test is checked")
    ax.set_ylabel("False positive rate (%)")
    ax.set_title("Continuous Monitoring Inflates False Positives\n(true effect = 0, both arms identical)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, max(sig_by_day.max() * 110, 10))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sig_by_day, fixed_horizon_rate, final_peeking_rate = run_simulation()

    print("=== Peeking simulation (true effect = 0) ===")
    print(f"Monte Carlo trials: {N_TRIALS}, window: {N_DAYS} days, "
          f"{DAILY_N_PER_ARM}/arm/day")
    print(f"\nFixed-horizon false positive rate (check once, day {N_DAYS}): "
          f"{fixed_horizon_rate:.1%}  (nominal alpha = {ALPHA:.0%})")
    print(f"Continuous-peeking false positive rate (stop at first p<0.05): "
          f"{final_peeking_rate:.1%}")
    print(f"\nInflation factor: {final_peeking_rate / ALPHA:.1f}x the nominal rate")

    plot_results(sig_by_day, fixed_horizon_rate, "figures/peeking_false_positive_rate.png")

    with open("results/peeking_results.json", "w") as f:
        json.dump({
            "n_trials": N_TRIALS, "n_days": N_DAYS, "daily_n_per_arm": DAILY_N_PER_ARM,
            "alpha": ALPHA, "fixed_horizon_fp_rate": float(fixed_horizon_rate),
            "continuous_peeking_fp_rate": float(final_peeking_rate),
            "fp_rate_by_day": sig_by_day.tolist(),
        }, f, indent=2)
    print("\nFigure saved to figures/peeking_false_positive_rate.png")
