"""
Stage 1: Confounding stress test.

For each confounding level (0 to 1) and many random repeats:
  1. build a fake dataset with a KNOWN true elasticity (-2.5),
  2. estimate it with the naive method (plain OLS, no controls),
  3. estimate it with DML (all controls),
  4. estimate it with DML when flyers/displays are HIDDEN from the model.
Then save the results and draw the main chart.

Run from the project folder:
    python -m src.stress_test --repeats 3     (quick check, a few minutes)
    python -m src.stress_test                 (full run, uses n_repeats from config)
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.causal import dml_elasticity, naive_elasticity
from src.simulator import load_config, simulate

# Controls DML is allowed to see (all are things a real analyst would have)
CONTROLS = ["holiday", "week_of_year", "category", "store_product",
            "lag1_log_units", "lag2_log_units", "roll8_log_units", "lag1_vs_normal",
            "lag1_promo", "sister_promos", "log_base_price",
            "feature", "display"]
# Same, but flyers and displays are hidden (the honest limit of DML)
CONTROLS_HIDDEN = [c for c in CONTROLS if c not in ("feature", "display")]


def run(n_repeats=None):
    cfg = load_config()
    truth = cfg["simulator"]["true_elasticity"]["temporary_discount"]
    levels = cfg["simulator"]["confounding_levels"]
    n_repeats = n_repeats or cfg["simulator"]["n_repeats"]
    warmup = cfg["split"]["warmup_weeks"]
    n_blocks = cfg["split"]["dml"]["n_time_blocks"]
    base_seed = cfg["project"]["random_seed"]

    results = []
    start = time.time()
    for level in levels:
        for r in range(n_repeats):
            seed = base_seed + 1000 * r + int(level * 100)
            df = simulate(level, seed, cfg)
            df = df[df["week"] > warmup]  # lag features need warm-up weeks

            dml = dml_elasticity(df, CONTROLS, n_blocks=n_blocks, seed=seed)
            hidden = dml_elasticity(df, CONTROLS_HIDDEN, n_blocks=n_blocks, seed=seed)
            results.append({
                "confounding": level, "repeat": r, "truth": truth,
                "naive": naive_elasticity(df),
                "dml": dml["estimate"], "dml_ci_low": dml["ci_low"], "dml_ci_high": dml["ci_high"],
                "dml_hidden_flyers": hidden["estimate"],
                "helper_rmse_outcome": dml["rmse_outcome_helper"],
                "helper_rmse_treatment": dml["rmse_treatment_helper"],
            })
        print(f"confounding {level:.1f} done  ({time.time() - start:.0f}s so far)")

    res = pd.DataFrame(results)
    res["dml_covers_truth"] = (res["dml_ci_low"] <= truth) & (truth <= res["dml_ci_high"])
    res.to_csv("reports/stress_test_results.csv", index=False)

    summary = res.groupby("confounding").agg(
        naive_mean=("naive", "mean"),
        dml_mean=("dml", "mean"),
        dml_hidden_mean=("dml_hidden_flyers", "mean"),
        dml_ci_coverage=("dml_covers_truth", "mean"),
    ).round(3)
    summary["naive_error_pct"] = ((summary["naive_mean"] - truth) / abs(truth) * 100).round(1)
    summary["dml_error_pct"] = ((summary["dml_mean"] - truth) / abs(truth) * 100).round(1)
    summary.to_csv("reports/stress_test_summary.csv")
    print("\n", summary.to_string())

    draw_chart(res, truth)
    return res, summary


def draw_chart(res, truth):
    g = res.groupby("confounding")
    x = g.size().index.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for col, label, color in [("naive", "Naive OLS (no controls)", "#d62728"),
                              ("dml_hidden_flyers", "DML, flyers/displays hidden", "#ff7f0e"),
                              ("dml", "DML, all controls", "#1f77b4")]:
        mean = g[col].mean().to_numpy()
        low = g[col].quantile(0.05).to_numpy()
        high = g[col].quantile(0.95).to_numpy()
        ax.plot(x, mean, marker="o", color=color, label=label)
        ax.fill_between(x, low, high, color=color, alpha=0.15)

    ax.axhline(truth, color="black", linestyle="--", label=f"Truth ({truth})")
    ax.axhspan(truth * 1.1, truth * 0.9, color="grey", alpha=0.12, label="Target: truth ±10%")
    ax.set_xlabel("Confounding strength (0 = random promotions, 1 = promotions follow demand)")
    ax.set_ylabel("Estimated temporary-discount elasticity")
    ax.set_title("Confounding stress test: naive vs. DML (known true elasticity)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("reports/figures/stress_test.png", dpi=150)
    print("Chart saved to reports/figures/stress_test.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=None,
                        help="repeats per confounding level (default: n_repeats in config)")
    args = parser.parse_args()
    run(args.repeats)
