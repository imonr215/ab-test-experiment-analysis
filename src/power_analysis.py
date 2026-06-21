"""
power_analysis.py

Pre-experiment design check: how many visitors per arm do we need to
reliably detect the smallest lift worth caring about? This is meant to be
run *before* the experiment (or before generating the synthetic data) —
exactly like a real experiment design doc.

Run:
    python src/power_analysis.py
"""

import sys

sys.path.insert(0, "src")
from stats_utils import required_sample_size_two_proportions, achieved_power_two_proportions

BASELINE_CONVERSION = 0.080   # control conversion rate
MIN_DETECTABLE_RELATIVE_LIFT = 0.15   # smallest lift worth shipping for
ALPHA = 0.05
POWER = 0.80

PLANNED_N_PER_ARM = 12_000   # what we'll actually run (data generation target)


def main():
    required_n = required_sample_size_two_proportions(
        BASELINE_CONVERSION, MIN_DETECTABLE_RELATIVE_LIFT, alpha=ALPHA, power=POWER
    )
    p2 = BASELINE_CONVERSION * (1 + MIN_DETECTABLE_RELATIVE_LIFT)

    print("=== Pre-experiment power analysis ===")
    print(f"Baseline conversion rate:        {BASELINE_CONVERSION:.1%}")
    print(f"Minimum detectable relative lift: {MIN_DETECTABLE_RELATIVE_LIFT:.0%} "
          f"({BASELINE_CONVERSION:.1%} -> {p2:.1%})")
    print(f"Alpha (two-sided): {ALPHA} | Target power: {POWER:.0%}")
    print(f"\nRequired N per arm: {required_n:,}")
    print(f"Planned N per arm:  {PLANNED_N_PER_ARM:,}")

    if PLANNED_N_PER_ARM >= required_n:
        achieved = achieved_power_two_proportions(
            BASELINE_CONVERSION, p2, PLANNED_N_PER_ARM, alpha=ALPHA
        )
        print(f"\n[OK] Planned sample exceeds the requirement.")
        print(f"Achieved power at planned N for the {MIN_DETECTABLE_RELATIVE_LIFT:.0%} "
              f"MDE: {achieved:.1%}")
    else:
        print(f"\n[WARNING] Planned N is below the required sample size — "
              f"the test would be underpowered for this MDE.")

    # Sanity check: tablet traffic is ~7% of volume, so a subgroup cut will
    # have a much smaller effective N. Flag this explicitly up front.
    tablet_share = 0.07
    tablet_n_per_arm = int(PLANNED_N_PER_ARM * tablet_share)
    tablet_required = required_sample_size_two_proportions(
        BASELINE_CONVERSION, MIN_DETECTABLE_RELATIVE_LIFT, alpha=ALPHA, power=POWER
    )
    print(f"\n--- Subgroup power check (tablet, ~{tablet_share:.0%} of traffic) ---")
    print(f"Tablet N per arm at planned scale: ~{tablet_n_per_arm:,}")
    print(f"Required N per arm for the same MDE: {tablet_required:,}")
    if tablet_n_per_arm < tablet_required:
        print("[Flagged in advance] The tablet subgroup will likely be underpowered "
              "for this MDE — a null result there should not be read as 'no effect.'")


if __name__ == "__main__":
    main()
