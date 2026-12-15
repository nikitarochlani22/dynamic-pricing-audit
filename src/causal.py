"""
Elasticity estimators.

naive_elasticity : plain OLS of log sales on log price, no controls.
dml_elasticity   : Double Machine Learning (partialling out) with
                   two LightGBM helper models and time-block cross-fitting.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb


def naive_elasticity(df, outcome="log_units", treatment="log_price_ratio", extra=("log_base_price",)):
    """Plain OLS (no penalty, no controls except `extra`). Returns the treatment coefficient."""
    cols = [treatment] + list(extra)
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])
    y = df[outcome].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[1]


def time_blocks(weeks, n_blocks):
    """Split the weeks into n_blocks consecutive blocks. Returns a block id per row."""
    unique_weeks = np.sort(np.unique(weeks))
    edges = np.array_split(unique_weeks, n_blocks)
    block_of_week = {w: b for b, block in enumerate(edges) for w in block}
    return np.array([block_of_week[w] for w in weeks])


def _helper_model(seed):
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, random_state=seed, verbose=-1)


def dml_elasticity(df, controls, outcome="log_units", treatment="log_price_ratio",
                   n_blocks=4, cluster="store_product", categorical=("store_product",), seed=42):
    """Double ML (partially linear model, partialling out).

    1. Helper 1 predicts the outcome from the controls.
    2. Helper 2 predicts the treatment from the controls.
    3. Both are trained on other time blocks and predict the held-out block (cross-fitting).
    4. Final step: plain OLS (no penalty) of outcome leftovers on treatment leftovers.

    Returns a dict with the estimate, its standard error (clustered by store-product,
    because weeks of the same product are related), the 95% interval and helper errors.
    """
    X = df[list(controls)].copy()
    for c in categorical:
        if c in X:
            X[c] = X[c].astype("category")
    y = df[outcome].to_numpy(float)
    d = df[treatment].to_numpy(float)
    blocks = time_blocks(df["week"].to_numpy(), n_blocks)

    y_hat = np.zeros(len(df))
    d_hat = np.zeros(len(df))
    for b in range(n_blocks):
        train, test = blocks != b, blocks == b
        m_y = _helper_model(seed).fit(X[train], y[train])
        m_d = _helper_model(seed).fit(X[train], d[train])
        y_hat[test] = m_y.predict(X[test])
        d_hat[test] = m_d.predict(X[test])

    u = y - y_hat  # outcome leftovers
    v = d - d_hat  # treatment leftovers
    theta = np.sum(v * u) / np.sum(v * v)  # final step: OLS, no penalty

    # clustered standard error
    psi = (u - theta * v) * v
    psi_by_cluster = pd.Series(psi).groupby(df[cluster].to_numpy()).sum().to_numpy()
    se = np.sqrt(np.sum(psi_by_cluster ** 2)) / np.sum(v * v)

    return {
        "estimate": theta,
        "se": se,
        "ci_low": theta - 1.96 * se,
        "ci_high": theta + 1.96 * se,
        "rmse_outcome_helper": float(np.sqrt(np.mean(u ** 2))),
        "rmse_treatment_helper": float(np.sqrt(np.mean(v ** 2))),
    }
