"""
Stage 1, Step 7: turn the stress-test results into two findings.

Part A - Flip point: at each confounding level and margin, does naive's
         wrong elasticity lead to a wrong DISCOUNT, and how much real profit
         does that lose?
Part B - Calibrated intervals: widen DML's 95% intervals by the bias the
         simulator measured, and check that coverage gets close to 95%.

Reads   reports/stress_test_results.csv  (made by src/stress_test.py)
Writes  reports/flip_point_summary.csv
        reports/calibrated_coverage.csv
        reports/figures/flip_point.png
        reports/figures/calibrated_coverage.png

Run from the project folder:
    python -m src.stage1_analysis
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.simulator import load_config


# ---------------------------------------------------------------------
# Part A: flip point
# ---------------------------------------------------------------------
def profit(discount, elasticity, margin):
    """Profit of one product for a given discount, in 'normal-week' units.

    Prices are measured relative to the regular price (regular price = 1),
    and sales relative to a normal week (normal sales = 1). So:
        shelf price = 1 - discount
        unit cost   = 1 - margin
        sales       = (1 - discount) ** elasticity
    This simple version uses price, margin and elasticity only. The post-promo
    dip and cannibalization are added later, once their estimates are checked.
    """
    price = 1 - discount
    cost = 1 - margin
    return (price - cost) * price ** elasticity


def best_discount(elasticity, margin, grid):
    """The discount on the grid with the highest profit, BELIEVING this elasticity."""
    profits = [profit(d, elasticity, margin) for d in grid]
    return grid[int(np.argmax(profits))]


def flip_point_analysis(res, cfg):
    truth = cfg["simulator"]["true_elasticity"]["temporary_discount"]
    g = cfg["naive_policy"]["discount_grid"]
    grid = np.round(np.arange(g["min"], g["max"] + 1e-9, g["step"]), 4)
    margins = cfg["corrected_policy"]["margins"]

    rows = []
    for margin in margins:
        d_true = best_discount(truth, margin, grid)  # the right decision
        best_real_profit = profit(d_true, truth, margin)
        for _, r in res.iterrows():
            out = {"margin": margin, "confounding": r["confounding"], "repeat": r["repeat"],
                   "true_best_discount": d_true}
            for method in ["naive", "dml"]:
                d = best_discount(r[method], margin, grid)        # what the method recommends
                real = profit(d, truth, margin)                     # what that REALLY earns
                claimed = profit(d, r[method], margin)              # what the method THINKS it earns
                out[f"{method}_discount"] = d
                out[f"{method}_wrong_decision"] = d != d_true
                out[f"{method}_profit_lost_pct"] = (best_real_profit - real) / best_real_profit * 100
                out[f"{method}_claimed_vs_real_pct"] = (claimed - real) / real * 100
            rows.append(out)
    detail = pd.DataFrame(rows)

    summary = detail.groupby(["margin", "confounding"]).agg(
        true_best_discount=("true_best_discount", "first"),
        naive_avg_discount=("naive_discount", "mean"),
        naive_wrong_share=("naive_wrong_decision", "mean"),
        naive_profit_lost_pct=("naive_profit_lost_pct", "mean"),
        naive_claimed_vs_real_pct=("naive_claimed_vs_real_pct", "mean"),
        dml_avg_discount=("dml_discount", "mean"),
        dml_wrong_share=("dml_wrong_decision", "mean"),
        dml_profit_lost_pct=("dml_profit_lost_pct", "mean"),
    ).round(3).reset_index()

    # flip point = first confounding level where MOST naive runs pick the wrong discount
    flips = {}
    for margin, s in summary.groupby("margin"):
        wrong = s[s["naive_wrong_share"] >= 0.5]
        flips[margin] = None if wrong.empty else float(wrong["confounding"].min())
    return summary, flips


def draw_flip_chart(summary, flips, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {0.2: "#2ca02c", 0.3: "#1f77b4", 0.4: "#d62728"}
    for margin, s in summary.groupby("margin"):
        c = colors.get(margin, None)
        axes[0].plot(s["confounding"], s["naive_wrong_share"] * 100, marker="o", color=c,
                     label=f"Naive, margin {margin:.0%}")
        axes[0].plot(s["confounding"], s["dml_wrong_share"] * 100, linestyle="--", color=c,
                     label=f"DML, margin {margin:.0%}")
        axes[1].plot(s["confounding"], s["naive_profit_lost_pct"], marker="o", color=c,
                     label=f"Naive, margin {margin:.0%}")
        axes[1].plot(s["confounding"], s["dml_profit_lost_pct"], linestyle="--", color=c,
                     label=f"DML, margin {margin:.0%}")
        if flips[margin] is not None:
            axes[0].axvline(flips[margin], color=c, alpha=0.3)
    axes[0].axhline(50, color="grey", linestyle=":")
    axes[0].set_title("How often the method picks the WRONG discount")
    axes[0].set_ylabel("% of runs with a wrong decision")
    axes[1].set_title("Real profit lost vs. the right decision")
    axes[1].set_ylabel("% of best possible profit lost")
    for ax in axes:
        ax.set_xlabel("Confounding strength")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Flip point: when does naive's wrong elasticity start costing money?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------
# Part B: calibrated intervals
# ---------------------------------------------------------------------
def calibrated_intervals(res, cfg):
    truth = cfg["simulator"]["true_elasticity"]["temporary_discount"]
    res = res.copy()
    res["se"] = (res["dml_ci_high"] - res["dml_ci_low"]) / (2 * 1.96)

    # Fair test: measure the bias on the FIRST half of the repeats,
    # then check coverage only on the SECOND half (runs the correction never saw).
    half = res["repeat"].max() // 2
    learn, check = res[res["repeat"] <= half], res[res["repeat"] > half].copy()

    by_level = learn.groupby("confounding").agg(dml_mean=("dml", "mean"))
    by_level["bias"] = by_level["dml_mean"] - truth
    # one correction for ALL levels: on real data we don't know the confounding level,
    # so we use the worst (largest) bias seen in the simulator
    extra = float(by_level["bias"].abs().max())
    res = check

    res["cal_low"] = res["dml"] - (1.96 * res["se"] + extra)
    res["cal_high"] = res["dml"] + (1.96 * res["se"] + extra)
    res["cal_covers"] = (res["cal_low"] <= truth) & (truth <= res["cal_high"])

    table = res.groupby("confounding").agg(
        original_coverage=("dml_covers_truth", "mean"),
        calibrated_coverage=("cal_covers", "mean"),
        original_width=("se", lambda s: (2 * 1.96 * s).mean()),
    ).round(3)
    table["calibrated_width"] = (table["original_width"] + 2 * extra).round(3)
    table["bias"] = by_level["bias"].round(3)
    return table, extra


def draw_coverage_chart(table, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table.index, table["original_coverage"] * 100, marker="o", color="#d62728",
            label="Original DML interval")
    ax.plot(table.index, table["calibrated_coverage"] * 100, marker="o", color="#1f77b4",
            label="Calibrated interval (widened by simulator bias)")
    ax.axhspan(90, 95, color="grey", alpha=0.15, label="Target 90-95%")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Confounding strength")
    ax.set_ylabel("% of runs where the interval contains the truth")
    ax.set_title("DML interval coverage: original vs. calibrated")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------
if __name__ == "__main__":
    cfg = load_config()
    res = pd.read_csv("reports/stress_test_results.csv")

    print("=== Part A: flip point ===")
    summary, flips = flip_point_analysis(res, cfg)
    summary.to_csv("reports/flip_point_summary.csv", index=False)
    for margin, s in summary.groupby("margin"):
        print(f"\nMargin {margin:.0%}  (right decision: {s['true_best_discount'].iloc[0]:.0%} discount)")
        print(s[["confounding", "naive_avg_discount", "naive_wrong_share", "naive_profit_lost_pct",
                 "naive_claimed_vs_real_pct", "dml_wrong_share", "dml_profit_lost_pct"]].to_string(index=False))
        point = flips[margin]
        print("  -> Flip point:", "never (naive stays right)" if point is None else f"confounding {point}")
    draw_flip_chart(summary, flips, "reports/figures/flip_point.png")

    print("\n=== Part B: calibrated intervals ===")
    table, extra = calibrated_intervals(res, cfg)
    table.to_csv("reports/calibrated_coverage.csv")
    print(f"Widening added on each side: {extra:.3f} (largest bias seen in the simulator)\n")
    print(table.to_string())
    draw_coverage_chart(table, "reports/figures/calibrated_coverage.png")
    print("\nCharts saved to reports/figures/flip_point.png and reports/figures/calibrated_coverage.png")
