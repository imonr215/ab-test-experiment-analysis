# A/B Test Analysis: Checkout Redesign

An end-to-end analysis of a (simulated) A/B test evaluating a redesigned
one-page checkout against the existing multi-step flow — built the way an
experiment is actually run in industry: design the test *first*, check the
randomization, read the primary metric, then guardrails and subgroups, and
correct for the fact that you ran many tests at once.

> **Note on data:** the dataset is **synthetic**, generated from a known
> ground-truth model so the statistical conclusions can be checked against
> what's actually true. The treatment effect is real but deliberately
> *heterogeneous* (large on mobile, negligible on tablet), and the redesign
> is built to move *whether* people buy, not *how much* — both of which the
> analysis recovers without being told. Generation logic is in
> [`src/generate_data.py`](src/generate_data.py).

## Why this project

"Run an A/B test" is easy; running one *correctly* is where most analyses
fall down. This project is organized around the mistakes that matter:
designing for a minimum detectable effect instead of stopping whenever a
result looks good, separating an effect on conversion from an effect on
basket size, not over-reading an underpowered subgroup, and correcting for
multiple comparisons. The headline deliverable is the
[peeking simulation](#the-peeking-trap-why-you-cant-stop-a-test-early) — a
from-scratch demonstration that checking a test daily and stopping at the
first significant result inflates the false-positive rate to ~23%, nearly
5x the 5% it's assumed to be.

## The workflow

### 1. Power analysis — *before* looking at any data
Designed to detect a **15% relative lift** on a **8% baseline** at 80% power,
α = 0.05 → **8,565 visitors per arm** required. The test was scaled to 12,000
per arm (≈91% power for that effect). The same calculation flags in advance
that the tablet subgroup (~7% of traffic) will be badly underpowered — so a
null result there is expected, not informative. See
[`src/power_analysis.py`](src/power_analysis.py).

### 2. Randomization balance check
Before trusting any result, confirm the arms are comparable. A chi-square
test of independence on each covariate (device, traffic source, returning
vs. new) against assignment — all p > 0.05, i.e. balanced, exactly as a
clean randomization should produce.

### 3. Primary metric — conversion rate
| | Control | Treatment |
|---|---|---|
| Conversion rate | 8.95% | 10.56% |
| | | **+18.0% relative lift** |

95% CI on the absolute difference [+0.86pp, +2.36pp], z = 4.20, p < 0.0001.

![Conversion rate by arm](figures/conversion_rate.png)

### 4. Revenue, and a guardrail
Revenue per visitor rose **+15.4%** (p = 0.001). But average order value
*among people who converted* was flat (p = 0.27) — the redesign brought in
more buyers, it didn't change how much each spent. Keeping these two metrics
distinct matters: revenue-per-visitor is the business question; order value
is a guardrail confirming *where* the lift came from.

![Revenue metrics](figures/revenue.png)

### 5. Subgroup analysis — where the effect lives
The aggregate "+18%" hides most of the story. The lift is concentrated on
mobile (+26.7%, p < 0.0001); desktop is positive but not significant, and
tablet shows nothing — consistent with a one-page flow removing the most
friction exactly where checkout friction is worst.

![Treatment effect by device](figures/subgroup_lift.png)

The tablet null is **not** evidence the redesign hurts tablet users — the
power analysis already told us that subgroup is too small to call. That
distinction (absence of evidence vs. evidence of absence) is the entire point
of doing the power analysis up front.

### 6. Multiple comparison correction
Six tests were run (primary + revenue + guardrail + three subgroups). Testing
at α = 0.05 six times inflates the chance of a false positive, so results are
re-checked under both Bonferroni (adjusted α = 0.0083) and
Benjamini-Hochberg (FDR). The conversion, revenue, and mobile-subgroup
effects survive both corrections; the non-significant results stay
non-significant. The real wins are robust — they aren't artifacts of testing
many things.

## The peeking trap: why you can't stop a test early

This is the part most worth reading. A common workflow is to watch the
dashboard and ship the moment p drops below 0.05. To show what that does,
[`src/peeking_simulation.py`](src/peeking_simulation.py) runs 4,000 simulated
A/A tests — **identical** conversion rates in both arms, so every "win" is by
definition false — under two stopping rules:

- **Fixed horizon** (look once, at the end): false positive rate **5.5%** ✓ ≈ the nominal 5%
- **Continuous peeking** (stop at first p < 0.05): false positive rate **23.3%** ✗

![Peeking inflates false positives](figures/peeking_false_positive_rate.png)

Same data, same effect (none) — the only thing that changed is *how often you
looked*. This is why fixed sample sizes (from step 1) and pre-registered
stopping rules exist, and why sequential testing needs corrected boundaries
rather than a naive daily p-value.

## Repo structure

```
.
├── data/
│   └── experiment_data.csv          # generated, user-level (24k rows)
├── src/
│   ├── stats_utils.py               # z-test, Welch's t, power, BH / Bonferroni (from formulas)
│   ├── power_analysis.py            # pre-experiment design check
│   ├── generate_data.py             # synthetic experiment with known ground truth
│   ├── analyze_experiment.py        # the full readout
│   └── peeking_simulation.py        # continuous-monitoring false-positive demo
├── figures/                         # generated charts
├── results/                         # generated JSON (full numeric results)
├── run_all.py                       # runs everything in realistic order
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

Everything is seeded, so results are fully reproducible. The peeking
simulation takes ~10–15 seconds; the rest is near-instant.

## A note on the statistics

The tests (two-proportion z-test with pooled/unpooled SE handled correctly,
Welch's t-test, closed-form power, Bonferroni and Benjamini-Hochberg) are
implemented directly from their formulas in
[`src/stats_utils.py`](src/stats_utils.py) rather than called from a stats
package, so the math is auditable rather than hidden behind a library. SciPy
is used only for the underlying normal/t distribution functions.

## Tech stack

Python · NumPy · pandas · SciPy · matplotlib · seaborn
