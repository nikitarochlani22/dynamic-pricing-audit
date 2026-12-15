"""
Stage 1, Step 9: recovery checks.

The simulator has known effects. Can DML find them again?
  1. Regular-price elasticity        (truth -0.5)
  2. Flyer effect                    (truth +40%)
  3. Display effect                  (truth +25%)
  4. Post-promotion dip              (truth -15%)
  5. Cannibalization per sister promotion (truth read from the simulator's hidden columns)

Two "lessons" are also measured on purpose (bad controls):
  - regular price WITH lagged sales as controls  -> hides most of the effect
  - dip WITH last week's raw sales as a control   -> badly overstates the dip

Run from the project folder:
    python -m src.recovery_checks               (5 repeats per level, ~10-15 minutes)
    python -m src.recovery_checks --repeats 2   (quick check)
"""

import argparse
import time

import numpy as np
import pandas as pd

from src.causal import dml_elasticity
from src.simulator import load_config, simulate

LEVELS = [0.0, 0.5, 1.0]  # no, medium and strong confounding

BASIC = ["holiday", "week_of_year", "category", "store_product", "log_base_price"]
HISTORY = ["lag1_log_units", "lag2_log_units", "roll8_log_units", "lag1_vs_normal"]


def add_lagged_decisions(df):
    """Last week's discount, flyer and display for each product-store."""
    df = df.sort_values(["store_product", "week"]).copy()
    g = df.groupby("store_product")
    for col in ["log_price_ratio", "feature", "display"]:
        df["lag1_" + col] = g[col].shift(1)
    return df


def one_run(df, n_blocks, seed):
    est = {}
    run = lambda controls, treatment: dml_elasticity(df, controls, treatment=treatment,
                                                    n_blocks=n_blocks, seed=seed)["estimate"]

    # own discount, flyer and display (all controls)
    full = BASIC + HISTORY + ["lag1_promo", "sister_promos"]
    e_own = run(full + ["feature", "display"], "log_price_ratio")
    e_flyer = run(full + ["display", "log_price_ratio"], "feature")
    e_display = run(full + ["feature", "log_price_ratio"], "display")
    est["discount_elasticity"] = e_own
    est["flyer_pct"] = (np.exp(e_flyer) - 1) * 100
    est["display_pct"] = (np.exp(e_display) - 1) * 100

    # regular price: NO lagged sales (a permanent price change is already inside them)
    reg_controls = BASIC[:-1] + ["lag1_promo", "sister_promos", "feature", "display", "log_price_ratio"]
    est["regular_elasticity"] = run(reg_controls, "log_base_price")
    est["regular_elasticity_BAD_with_lags"] = run(reg_controls + HISTORY, "log_base_price")

    # dip: control for last week's sales WITHOUT last week's promotion boost
    df["lag1_units_no_promo"] = df["lag1_log_units"] - (e_own * df["lag1_log_price_ratio"]
                                                        + e_flyer * df["lag1_feature"]
                                                        + e_display * df["lag1_display"])
    dip_controls = BASIC + ["lag2_log_units", "lag1_units_no_promo", "sister_promos",
                            "feature", "display", "log_price_ratio"]
    est["dip_pct"] = (np.exp(run(dip_controls, "lag1_promo")) - 1) * 100
    bad_dip_controls = BASIC + HISTORY + ["sister_promos", "feature", "display", "log_price_ratio"]
    est["dip_pct_BAD_with_raw_lag1"] = (np.exp(run(bad_dip_controls, "lag1_promo")) - 1) * 100

    # cannibalization: effect of ONE more sister product on promotion
    cross_controls = BASIC + HISTORY + ["lag1_promo", "feature", "display", "log_price_ratio"]
    est["cannibalization_pct_per_sister_promo"] = (np.exp(run(cross_controls, "sister_promos")) - 1) * 100
    # the truth for this one comes from the simulator's hidden loss column
    true_slope = np.polyfit(df["sister_promos"], np.log(1 - df["true_loss_fraction"]), 1)[0]
    est["TRUE_cannibalization_pct_per_sister_promo"] = (np.exp(true_slope) - 1) * 100
    return est


def main(n_repeats):
    cfg = load_config()
    sim = cfg["simulator"]
    warmup = cfg["split"]["warmup_weeks"]
    n_blocks = cfg["split"]["dml"]["n_time_blocks"]
    base_seed = cfg["project"]["random_seed"]
    tol = cfg.get("targets", {}).get("simulator", {}).get("dip_cannibalization_tolerance", 0.20)
    reg_tol = cfg.get("targets", {}).get("simulator", {}).get("regular_elasticity_abs_tol", 0.15)

    rows, start = [], time.time()
    for level in LEVELS:
        for r in range(n_repeats):
            seed = base_seed + 7000 + 100 * r + int(level * 10)
            df = add_lagged_decisions(simulate(level, seed, cfg))
            df = df[df["week"] > warmup].copy()
            rows.append({"confounding": level, "repeat": r, **one_run(df, n_blocks, seed)})
        print(f"confounding {level:.1f} done  ({time.time() - start:.0f}s so far)")

    res = pd.DataFrame(rows)
    res.to_csv("reports/recovery_checks_results.csv", index=False)
    mean = res.groupby("confounding").mean(numeric_only=True).drop(columns="repeat")

    truths = {
        "discount_elasticity": sim["true_elasticity"]["temporary_discount"],
        "regular_elasticity": sim["true_elasticity"]["regular_price"],
        "flyer_pct": sim["effects"]["feature_lift"] * 100,
        "display_pct": sim["effects"]["display_lift"] * 100,
        "dip_pct": sim["effects"]["post_promo_dip"] * 100,
    }
    lines = []
    for level, m in mean.iterrows():
        for name, truth in truths.items():
            ok = (abs(m[name] - truth) <= reg_tol) if name == "regular_elasticity" \
                else (abs(m[name] - truth) <= tol * abs(truth))
            lines.append({"confounding": level, "effect": name, "truth": truth,
                          "estimate": round(m[name], 3), "pass": ok})
        t = m["TRUE_cannibalization_pct_per_sister_promo"]
        e = m["cannibalization_pct_per_sister_promo"]
        lines.append({"confounding": level, "effect": "cannibalization_pct_per_sister_promo",
                      "truth": round(t, 3), "estimate": round(e, 3), "pass": abs(e - t) <= tol * abs(t)})
        lines.append({"confounding": level, "effect": "LESSON regular_elasticity_BAD_with_lags",
                      "truth": truths["regular_elasticity"],
                      "estimate": round(m["regular_elasticity_BAD_with_lags"], 3), "pass": None})
        lines.append({"confounding": level, "effect": "LESSON dip_pct_BAD_with_raw_lag1",
                      "truth": truths["dip_pct"],
                      "estimate": round(m["dip_pct_BAD_with_raw_lag1"], 3), "pass": None})
    summary = pd.DataFrame(lines)
    summary.to_csv("reports/recovery_checks_summary.csv", index=False)
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    main(parser.parse_args().repeats)
