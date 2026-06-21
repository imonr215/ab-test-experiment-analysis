"""
analyze_experiment.py

The actual experiment readout: randomization balance check, primary metric
test, secondary/guardrail metrics, subgroup (heterogeneity) analysis, and
multiple-comparison correction across everything tested.

Run:
    python src/analyze_experiment.py
Outputs:
    figures/*.png
    results/experiment_results.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, norm

sys.path.insert(0, "src")
from stats_utils import two_proportion_ztest, welch_ttest, benjamini_hochberg, bonferroni_correction

sns.set_theme(style="whitegrid")

DATA_PATH = "data/experiment_data.csv"
FIG_DIR = "figures"
RESULTS_DIR = "results"
ALPHA = 0.05


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def load_data():
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------- balance --
def balance_check(df):
    """Chi-square test of independence between each covariate and arm."""
    rows = []
    for col in ["device_type", "traffic_source", "returning_visitor"]:
        table = pd.crosstab(df[col], df["arm"])
        chi2, p, dof, _ = chi2_contingency(table)
        props = (table / table.sum(axis=0)).round(4)
        rows.append({"covariate": col, "chi2": round(chi2, 3), "p_value": round(p, 4),
                      "balanced": bool(p > ALPHA)})
        print(f"\n-- {col} --")
        print(props)
        print(f"chi2={chi2:.3f}, p={p:.4f} -> {'balanced' if p > ALPHA else 'IMBALANCED'}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------- metrics --
def primary_metric(df):
    ctrl = df[df.arm == "control"]
    trt = df[df.arm == "treatment"]
    res = two_proportion_ztest(ctrl.converted.sum(), len(ctrl), trt.converted.sum(), len(trt))
    print(f"\n=== PRIMARY METRIC: Conversion rate ===")
    print(f"Control:   {res.p1:.2%}  (n={len(ctrl)})")
    print(f"Treatment: {res.p2:.2%}  (n={len(trt)})")
    print(f"Absolute diff: {res.diff:+.2%}  |  Relative lift: {res.rel_lift:+.1%}")
    print(f"95% CI on diff: [{res.ci_low:+.2%}, {res.ci_high:+.2%}]")
    print(f"z={res.z:.3f}, p={res.p_value:.5f}")
    return res


def revenue_per_visitor(df):
    ctrl = df[df.arm == "control"]["order_value"]
    trt = df[df.arm == "treatment"]["order_value"]
    res = welch_ttest(ctrl, trt)
    print(f"\n=== SECONDARY (combined): Revenue per visitor ===")
    print(f"Control:   ${res.mean1:.2f}")
    print(f"Treatment: ${res.mean2:.2f}")
    print(f"Diff: ${res.diff:+.2f}  |  Relative lift: {res.rel_lift:+.1%}")
    print(f"95% CI on diff: [${res.ci_low:+.2f}, ${res.ci_high:+.2f}]")
    print(f"t={res.t_stat:.3f}, p={res.p_value:.5f}")
    return res


def aov_among_converters(df):
    conv = df[df.converted]
    ctrl = conv[conv.arm == "control"]["order_value"]
    trt = conv[conv.arm == "treatment"]["order_value"]
    res = welch_ttest(ctrl, trt)
    print(f"\n=== GUARDRAIL: Average order value (converters only) ===")
    print(f"Control:   ${res.mean1:.2f}  (n={len(ctrl)})")
    print(f"Treatment: ${res.mean2:.2f}  (n={len(trt)})")
    print(f"Diff: ${res.diff:+.2f}  |  95% CI: [${res.ci_low:+.2f}, ${res.ci_high:+.2f}]")
    print(f"t={res.t_stat:.3f}, p={res.p_value:.5f}")
    print("Note: this metric is conditioned on converting, so it's read as a guardrail")
    print("(did basket size change?), not as evidence about overall revenue impact —")
    print("revenue-per-visitor above is the unconditioned metric for that question.")
    return res


def subgroup_analysis(df):
    print(f"\n=== SUBGROUP (heterogeneity): Conversion rate by device ===")
    results = {}
    for device in ["mobile", "desktop", "tablet"]:
        sub = df[df.device_type == device]
        ctrl = sub[sub.arm == "control"]
        trt = sub[sub.arm == "treatment"]
        res = two_proportion_ztest(ctrl.converted.sum(), len(ctrl), trt.converted.sum(), len(trt))
        results[device] = res
        print(f"\n{device.upper()} (n_control={len(ctrl)}, n_treatment={len(trt)})")
        print(f"  {res.p1:.2%} -> {res.p2:.2%}  (lift {res.rel_lift:+.1%}), "
              f"95% CI [{res.ci_low:+.2%}, {res.ci_high:+.2%}], p={res.p_value:.4f}")
    return results


# ---------------------------------------------------------------- figures --
def plot_primary_metric(primary_res, out_path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    vals = [primary_res.p1, primary_res.p2]
    errs = [1.96 * np.sqrt(v * (1 - v) / 12000) for v in vals]  # approx per-arm CI
    bars = ax.bar(["Control", "Treatment"], vals, yerr=errs, capsize=6,
                   color=["#8A95A1", "#0F8B8D"])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.2%}",
                ha="center", fontweight="bold")
    ax.set_ylabel("Conversion rate")
    ax.set_title(f"Conversion Rate by Arm\n(+{primary_res.rel_lift:.1%} relative lift, "
                 f"p={fmt_p(primary_res.p_value)})")
    ax.set_ylim(0, max(vals) * 1.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_revenue(rpv_res, aov_res, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    vals = [rpv_res.mean1, rpv_res.mean2]
    bars = axes[0].bar(["Control", "Treatment"], vals, color=["#8A95A1", "#0F8B8D"])
    for bar, v in zip(bars, vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"${v:.2f}",
                     ha="center", fontweight="bold")
    axes[0].set_title(f"Revenue per Visitor\n(+{rpv_res.rel_lift:.1%}, p={fmt_p(rpv_res.p_value)})")
    axes[0].set_ylabel("$ per visitor")

    vals2 = [aov_res.mean1, aov_res.mean2]
    bars2 = axes[1].bar(["Control", "Treatment"], vals2, color=["#8A95A1", "#C9762B"])
    for bar, v in zip(bars2, vals2):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1, f"${v:.2f}",
                     ha="center", fontweight="bold")
    axes[1].set_title(f"Avg. Order Value (converters)\n(p={aov_res.p_value:.4f}, n.s.)")
    axes[1].set_ylabel("$ per order")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_subgroups(subgroup_results, out_path):
    devices = list(subgroup_results.keys())
    lifts = [subgroup_results[d].diff * 100 for d in devices]
    los = [subgroup_results[d].ci_low * 100 for d in devices]
    his = [subgroup_results[d].ci_high * 100 for d in devices]
    errs = [[l - lo for l, lo in zip(lifts, los)], [hi - l for hi, l in zip(his, lifts)]]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    y_pos = np.arange(len(devices))
    ax.errorbar(lifts, y_pos, xerr=errs, fmt="o", color="#0F8B8D", capsize=5, markersize=8)
    ax.axvline(0, color="#B23A48", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d.capitalize() for d in devices])
    ax.set_xlabel("Absolute lift in conversion rate (percentage points)")
    ax.set_title("Treatment Effect by Device (95% CI)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_data()

    balance = balance_check(df)
    primary = primary_metric(df)
    rpv = revenue_per_visitor(df)
    aov = aov_among_converters(df)
    subgroups = subgroup_analysis(df)

    # ---- multiple comparison correction across everything tested ----
    test_names = ["conversion_rate", "revenue_per_visitor", "aov_converters",
                  "subgroup_mobile", "subgroup_desktop", "subgroup_tablet"]
    p_values = [primary.p_value, rpv.p_value, aov.p_value,
                subgroups["mobile"].p_value, subgroups["desktop"].p_value,
                subgroups["tablet"].p_value]

    bh_reject = benjamini_hochberg(p_values, alpha=ALPHA)
    bonf_alpha, bonf_reject = bonferroni_correction(p_values, alpha=ALPHA)

    print(f"\n=== Multiple comparison correction across {len(p_values)} tests ===")
    print(f"Bonferroni adjusted alpha: {bonf_alpha:.5f}")
    for name, p, bh, bf in zip(test_names, p_values, bh_reject, bonf_reject):
        print(f"  {name:<22} p={p:.5f}  BH-significant={bh}  Bonferroni-significant={bf}")

    plot_primary_metric(primary, f"{FIG_DIR}/conversion_rate.png")
    plot_revenue(rpv, aov, f"{FIG_DIR}/revenue.png")
    plot_subgroups(subgroups, f"{FIG_DIR}/subgroup_lift.png")

    results = {
        "balance_check": balance.to_dict(orient="records"),
        "primary_conversion_rate": vars(primary),
        "revenue_per_visitor": vars(rpv),
        "aov_among_converters": vars(aov),
        "subgroups": {d: vars(r) for d, r in subgroups.items()},
        "multiple_comparison": {
            "tests": test_names,
            "p_values": p_values,
            "bonferroni_adjusted_alpha": bonf_alpha,
            "bonferroni_significant": bonf_reject,
            "bh_significant": bh_reject,
        },
    }
    with open(f"{RESULTS_DIR}/experiment_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    print(f"\nFigures saved to {FIG_DIR}/. Full results saved to {RESULTS_DIR}/experiment_results.json")


if __name__ == "__main__":
    main()
