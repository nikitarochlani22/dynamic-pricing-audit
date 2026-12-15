"""
Stage 1: Simulator - a fake grocery world where WE know the true answers.

Each row of the output is one product, in one store, in one week.
True effects (from configs/config.yaml):
  - temporary discount elasticity  (e.g. -2.5)
  - regular price elasticity       (e.g. -0.5)
  - flyer (feature) and display lifts
  - post-promotion dip
  - cannibalization of sister brands
  - a hidden, persistent demand shock (busy / quiet weeks)

The "confounding" knob (0 to 1) controls how much the simulated shopkeeper
runs promotions (with flyers and displays) when demand is ALREADY high.
At 0, promotions are random. At 1, they strongly follow demand.
"""

import numpy as np
import pandas as pd
import yaml

HOLIDAY_WEEKS = [5, 47, 51, 52]  # Super Bowl, Thanksgiving, Christmas, New Year (week of year)


def load_config(path="configs/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def simulate(confounding, seed, cfg):
    """Generate one fake dataset.

    confounding : float between 0 and 1 (the knob)
    seed        : random seed, so the same inputs always give the same data
    cfg         : the full config dictionary
    """
    sim = cfg["simulator"]
    rng = np.random.default_rng(seed)

    # ---------------- the shape of the fake world ----------------
    n_weeks = sim["n_weeks"]
    n_stores = sim["n_stores"]
    n_cat = sim["n_categories"]
    n_brand = sim["brands_per_category"]
    n_prod_per_brand = sim["products_per_brand"]
    n_products = n_cat * n_brand * n_prod_per_brand

    # one "unit" = one product in one store
    product = np.tile(np.arange(n_products), n_stores)
    store = np.repeat(np.arange(n_stores), n_products)
    category = product // (n_brand * n_prod_per_brand)
    brand = product // n_prod_per_brand  # brand id is unique across categories
    n_units = n_products * n_stores

    # ---------------- true effects ----------------
    e_temp = sim["true_elasticity"]["temporary_discount"]
    e_reg = sim["true_elasticity"]["regular_price"]
    fx = sim["effects"]
    rho = sim["demand_shock"]["persistence"]
    shock_sd = sim["demand_shock"]["std"]
    innov_sd = shock_sd * np.sqrt(1 - rho ** 2)  # keeps the shock's overall spread = shock_sd

    # each product-store has its own normal sales level (around 40 units a week)
    level = np.exp(rng.normal(np.log(40), 0.4, n_units))
    # each product has a starting regular price between $2 and $6
    start_price = rng.uniform(2, 6, n_products)[product]
    # each category has its own yearly seasonal pattern
    phase = rng.uniform(0, 2 * np.pi, n_cat)[category]

    # ---------------- storage for each week ----------------
    base_price = start_price.copy()
    shock = rng.normal(0, shock_sd, n_units)  # start the hidden shock at a random value
    last_units = np.full(n_units, np.nan)
    last_promo = np.zeros(n_units, dtype=bool)
    rows = []

    for t in range(1, n_weeks + 1):
        week_of_year = (t - 1) % 52 + 1
        holiday = week_of_year in HOLIDAY_WEEKS

        # hidden demand shock: 70% of last week's shock carries over + new noise
        shock = rho * shock + rng.normal(0, innov_sd, n_units)

        # regular (permanent) price: occasional random changes of up to +/-10%
        change = rng.random(n_units) < 0.02
        base_price = np.where(change, base_price * rng.uniform(0.9, 1.1, n_units), base_price)

        season = 0.10 * np.sin(2 * np.pi * week_of_year / 52 + phase) + (0.30 if holiday else 0.0)

        # ---- the shopkeeper's decisions (this is where confounding enters) ----
        # "z" = how strong LAST week's sales were, compared with normal.
        # The shopkeeper can see this; so can our models (through lag features).
        if t == 1:
            z = np.zeros(n_units)
        else:
            z = (np.log(last_units + 0.5) - np.log(level) - season) / shock_sd
            z = np.clip(z, -3, 3)

        promo_logit = np.log(0.15 / 0.85) + confounding * (1.2 * z + (1.0 if holiday else 0.0))
        promo = rng.random(n_units) < 1 / (1 + np.exp(-promo_logit))

        depth = 0.20 + confounding * 0.05 * z + rng.normal(0, 0.05, n_units)
        depth = np.where(promo, np.clip(depth, 0.05, 0.45), 0.0)

        # flyers and displays come with promotions MORE OFTEN as confounding rises
        p_feature = np.where(promo, 0.03 + confounding * 0.57, 0.03)
        p_display = np.where(promo, 0.02 + confounding * 0.38, 0.02)
        feature = rng.random(n_units) < p_feature
        display = rng.random(n_units) < p_display

        price = base_price * (1 - depth)
        post_promo = last_promo  # the week after ANY promotion week has the dip

        # ---- expected sales of each product on its own ----
        ad_lift = np.log(1 + fx["feature_lift"] * feature + fx["display_lift"] * display
                         + fx["feature_display_extra"] * (feature & display))
        no_promo_log_mu = (np.log(level) + season + shock
                           + e_reg * np.log(base_price / start_price)
                           + np.log(1 + fx["post_promo_dip"] * post_promo))
        log_mu = no_promo_log_mu + e_temp * np.log(1 - depth) + ad_lift
        mu = np.exp(log_mu)

        # ---- cannibalization: promotions steal sales from sister products ----
        # A share of each promoted product's EXTRA sales is taken from the OTHER
        # products in the same store and category, in proportion to their normal sales.
        normal_mu = np.exp(no_promo_log_mu)
        promo_extra = np.where(promo, mu - normal_mu, 0.0)
        stolen = fx["cannibalization_share"] * promo_extra
        group = store * n_cat + category  # same store, same category
        group_normal = np.bincount(group, normal_mu, n_stores * n_cat)[group]
        a = stolen / (group_normal - normal_mu)                   # loss per unit of a sister's normal sales
        a_group = np.bincount(group, a, n_stores * n_cat)[group]
        loss_fraction = np.minimum(a_group - a, 0.5)              # share of sales lost to the OTHER products
        # applied as a percentage, so it never changes the product's own price effect
        mu = mu * (1 - loss_fraction)

        units = rng.poisson(mu)

        # number of OTHER products in the same store and category on promotion
        sister_promos = np.bincount(group, promo, n_stores * n_cat)[group] - promo

        rows.append(pd.DataFrame({
            "week": t, "week_of_year": week_of_year, "holiday": int(holiday),
            "store": store, "category": category, "brand": brand, "product": product,
            "base_price": base_price, "price": price, "discount_depth": depth,
            "promo": promo.astype(int), "feature": feature.astype(int),
            "display": display.astype(int), "post_promo": post_promo.astype(int),
            "sister_promos": sister_promos, "units": units,
            # hidden truth (NEVER give these to models; kept only for checking)
            "true_shock": shock, "true_mu": mu, "true_season": season,
            "true_loss_fraction": loss_fraction, "true_level": level,
        }))

        last_units = units
        last_promo = promo

    df = pd.concat(rows, ignore_index=True)
    df["store_product"] = df["store"] * n_products + df["product"]
    # log(units + 0.5): the +0.5 avoids log(0) with less distortion than +1
    df["log_units"] = np.log(df["units"] + 0.5)
    df["log_price_ratio"] = np.log(df["price"] / df["base_price"])  # 0 when not on promo
    df["log_base_price"] = np.log(df["base_price"])

    # lag features: what happened in previous weeks (past only)
    df = df.sort_values(["store_product", "week"]).reset_index(drop=True)
    g = df.groupby("store_product")
    df["lag1_log_units"] = g["log_units"].shift(1)
    df["lag2_log_units"] = g["log_units"].shift(2)
    df["lag1_promo"] = g["promo"].shift(1)
    # average of the previous 8 weeks (the product-store's "normal" level, past only)
    df["roll8_log_units"] = g["log_units"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).mean())
    # how unusual last week was, compared with normal
    df["lag1_vs_normal"] = df["lag1_log_units"] - df["roll8_log_units"]
    return df


if __name__ == "__main__":
    # Quick look at one fake dataset:  python -m src.simulator
    cfg = load_config()
    df = simulate(confounding=0.5, seed=cfg["project"]["random_seed"], cfg=cfg)
    print("Rows:", len(df), "| columns:", len(df.columns))
    print("Products:", df["product"].nunique(), "| stores:", df["store"].nunique(),
          "| weeks:", df["week"].nunique())
    print("Average units per week:", round(df["units"].mean(), 1))
    print("Share of weeks on promotion:", round(df["promo"].mean(), 3))
    print("Average discount when on promotion:", round(df.loc[df["promo"] == 1, "discount_depth"].mean(), 3))
    print("Flyer rate: on promo", round(df.loc[df["promo"] == 1, "feature"].mean(), 2),
          "| not on promo", round(df.loc[df["promo"] == 0, "feature"].mean(), 2))
    print(df[["week", "store", "product", "base_price", "price", "discount_depth",
              "feature", "display", "units"]].head(10).to_string(index=False))
