"""
stats_utils.py

Self-contained statistical helpers for the experiment analysis — implemented
directly from the underlying formulas (rather than a black-box library call)
so the math is transparent and auditable.

Covers:
  - two-proportion z-test + confidence interval for the difference
  - Welch's t-test wrapper (via scipy) + confidence interval for the
    difference in means
  - sample size / power calculation for a two-proportion test
  - Bonferroni and Benjamini-Hochberg multiple-comparison corrections
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ProportionTestResult:
    p1: float
    p2: float
    diff: float          # p2 - p1 (treatment - control)
    rel_lift: float       # diff / p1
    se: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float


def two_proportion_ztest(success1, n1, success2, n2, alpha=0.05) -> ProportionTestResult:
    """
    success1/n1 = control, success2/n2 = treatment.
    Uses pooled SE for the hypothesis test (z, p-value) and unpooled SE for
    the confidence interval on the difference, which is standard practice
    (pooled assumes H0 is true; the CI should not).
    """
    p1, p2 = success1 / n1, success2 / n2
    p_pool = (success1 + success2) / (n1 + n2)

    se_pooled = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se_pooled if se_pooled > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z))

    se_unpooled = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    diff = p2 - p1
    ci_low, ci_high = diff - z_crit * se_unpooled, diff + z_crit * se_unpooled

    return ProportionTestResult(
        p1=p1, p2=p2, diff=diff, rel_lift=diff / p1 if p1 > 0 else float("nan"),
        se=se_unpooled, z=z, p_value=p_value, ci_low=ci_low, ci_high=ci_high,
    )


@dataclass
class MeanTestResult:
    mean1: float
    mean2: float
    diff: float
    rel_lift: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    df: float


def welch_ttest(sample1, sample2, alpha=0.05) -> MeanTestResult:
    """Welch's t-test (unequal variances) — control = sample1, treatment = sample2."""
    sample1, sample2 = np.asarray(sample1, dtype=float), np.asarray(sample2, dtype=float)
    t_stat, p_value = stats.ttest_ind(sample2, sample1, equal_var=False)

    n1, n2 = len(sample1), len(sample2)
    m1, m2 = sample1.mean(), sample2.mean()
    v1, v2 = sample1.var(ddof=1), sample2.var(ddof=1)

    se = np.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    diff = m2 - m1
    ci_low, ci_high = diff - t_crit * se, diff + t_crit * se

    return MeanTestResult(
        mean1=m1, mean2=m2, diff=diff, rel_lift=diff / m1 if m1 != 0 else float("nan"),
        t_stat=t_stat, p_value=p_value, ci_low=ci_low, ci_high=ci_high, df=df,
    )


def required_sample_size_two_proportions(p1, mde_relative, alpha=0.05, power=0.80):
    """
    Required N *per arm* to detect a relative lift of `mde_relative` over a
    baseline rate `p1`, via the standard closed-form two-proportion formula.
    """
    p2 = p1 * (1 + mde_relative)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    pooled_var = p1 * (1 - p1) + p2 * (1 - p2)
    n = ((z_alpha + z_beta) ** 2) * pooled_var / (p2 - p1) ** 2
    return int(np.ceil(n))


def achieved_power_two_proportions(p1, p2, n_per_arm, alpha=0.05):
    """Power actually achieved for a given per-arm sample size (post-hoc design check)."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(p1 * (1 - p1) / n_per_arm + p2 * (1 - p2) / n_per_arm)
    z_effect = abs(p2 - p1) / se
    power = stats.norm.sf(z_alpha - z_effect)
    return float(power)


def bonferroni_correction(p_values, alpha=0.05):
    """Returns (adjusted_alpha, [reject_bool, ...]) under Bonferroni."""
    m = len(p_values)
    adj_alpha = alpha / m
    return adj_alpha, [p < adj_alpha for p in p_values]


def benjamini_hochberg(p_values, alpha=0.05):
    """
    Benjamini-Hochberg FDR procedure. Returns a list of booleans (same order
    as input) indicating which hypotheses are rejected.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = sorted_p <= thresholds
    if not below.any():
        return [False] * m
    k = np.max(np.where(below))
    reject_sorted = np.zeros(m, dtype=bool)
    reject_sorted[: k + 1] = True
    reject = np.zeros(m, dtype=bool)
    reject[order] = reject_sorted
    return reject.tolist()
