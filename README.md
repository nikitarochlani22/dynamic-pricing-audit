# Auditable Dynamic Pricing Engine

**Causal elasticity (Double ML) + reward-hacking diagnostics for grocery promotions**

A pricing system that recommends promotion discounts to maximize profit, but first **audits itself**: it shows when naive ML pricing gives wrong advice, fixes it with causal ML, and only acts when it is confident.

> **Status:** Stage 0 (setup) and Stage 1 (simulator and method validation) complete. Stage 2 onward (real data: dunnhumby *Breakfast at the Frat*) in progress.

---

## Why this project

A store wants to know: *"If I discount this product, how many more will I sell, and will I make more profit?"*

Ordinary ML models answer this badly. In real data, discounts usually come **together with flyers, displays and busy weeks**, so a model that only looks at "discount vs. sales" gives the discount credit for all of that. This is **confounding**. A pricing optimizer built on such a model then **reward-hacks**: it maximizes a flawed objective and claims profits that do not exist.

This project:
1. **Proves** the problem on a simulator where the true answers are known (Stage 1, done).
2. Estimates the true effects on real retail data with **Double Machine Learning (DML)**.
3. Audits a naive pricing policy, fixes it, and quantifies the difference in money.
4. Ships the result as a FastAPI service.

---

## Rules before results

All key settings (time splits, the naive policy's discount grid, margins, guardrails and **target ranges for every result**) were written in [`configs/config.yaml`](configs/config.yaml) **before any results were produced**. The commit history shows this. Results that miss a target are reported, not hidden.

---

## Stage 1: Simulator and method validation

### The simulator
A fake grocery chain where **I set the true answers**: 18 products (2 categories × 3 brands × 3 products), 6 stores, 156 weeks (16,848 rows).

| True effect | Value |
|---|---|
| Temporary-discount elasticity | **−2.5** |
| Regular-price elasticity | **−0.5** |
| Flyer / display lift | +40% / +25% (+15% extra together) |
| Post-promotion dip | −15% |
| Cannibalization | 30% of a promotion's extra sales taken from sister products *(own assumption)* |
| Hidden demand shock | persistent busy/quiet weeks (AR(1), sd 0.25, persistence 0.7) |

The elasticities, lifts, dip and shock settings follow a 2026 known-answer study of retail forecasting (arXiv 2611.20811). A **confounding knob (0 to 1)** controls how much the simulated shopkeeper runs promotions (with flyers and displays) when demand is already high.

Code: [`src/simulator.py`](src/simulator.py)

### Finding 1: naive estimates break under confounding; DML does not

![Confounding stress test](reports/figures/stress_test.png)

50 fake worlds per confounding level (550 runs). Truth = −2.5.

| Confounding | Naive OLS | DML (all controls) | DML (flyers hidden) |
|---|---|---|---|
| 0.0 | −2.50 (0%) | −2.48 (1.0%) | −2.48 |
| 0.5 | −3.14 (26% off) | −2.46 (1.8%) | −2.94 |
| 1.0 | −3.36 (34% off) | −2.41 (3.7%) | −3.12 |

- **Naive** is correct only when promotions are random, then drifts up to **34% off**.
- **DML** stays within **3.7%** at every level (target: ±10%). ✅
- **DML with flyers hidden** drifts too: DML can only remove confounders that are in the data. This is why the real data's flyer/display columns matter.

Code: [`src/causal.py`](src/causal.py), [`src/stress_test.py`](src/stress_test.py)

### Finding 2: DML's confidence intervals are too narrow, and can be calibrated

DML's 95% intervals contained the truth in only **86%** of runs without confounding, falling to **16%** under strong confounding. **The pre-registered coverage target (90–95%) was missed.** The estimates are close, but DML is overconfident.

**Fix:** widen each interval by the largest bias the simulator measured (about 0.09). To keep the check fair, the bias was learned on half of the runs and coverage was tested on the other half.

![Calibrated coverage](reports/figures/calibrated_coverage.png)

| | Coverage on the 25 test runs (confounding 0 → 1) | Interval width |
|---|---|---|
| Original DML | 84% → 16% | ~0.10–0.12 |
| **Calibrated** | **100% → 92%** ✅ | ~0.28–0.30 |

*The text above uses all 50 runs (86% → 16%); this table uses only the 25 test runs that the correction never saw (84% → 16%).*
Calibrated intervals are about 2.5–3× wider, less precise but honest. This correction will be applied to the real-data estimates.

### Finding 3: a wrong elasticity only costs money when it crosses the decision line

A discount pays off only if **margin > 1 ÷ |elasticity|**. Using each method's estimate to pick the best discount (0–60% in 5% steps), then scoring that choice with the **true** demand:

![Flip point](reports/figures/flip_point.png)

- **40% margin:** naive picks the wrong discount in almost every run from confounding **0.1** onward, losing up to about **6%** of the best possible profit while overstating its own profit.
- **20% and 30% margin:** "no discount" is clearly best, so even naive's wrong elasticity does not change the decision.
- **DML** picks the right discount in essentially every run.

The larger damage is expected when a wrong elasticity is combined with **maximizing revenue instead of profit**. That is tested in Stage 7.

Code: [`src/stage1_analysis.py`](src/stage1_analysis.py)

### Finding 4: every effect the pricing formula needs can be recovered

| Effect | Truth | DML (confounding 0.5) | DML (confounding 1.0) | Target ±20% |
|---|---|---|---|---|
| Discount elasticity | −2.5 | −2.45 | −2.41 | ✅ |
| Regular-price elasticity | −0.5 | −0.43 | −0.50 | ✅ |
| Flyer | +40% | +38.4% | +40.5% | ✅ |
| Display | +25% | +24.4% | +26.5% | ✅ |
| Post-promotion dip | −15% | −16.1% | −16.2% | ✅ |
| Cannibalization (per sister promotion) | −5.9% / −10.2% | −5.6% | −8.8% | ✅ (slightly underestimated at strong confounding) |

Code: [`src/recovery_checks.py`](src/recovery_checks.py)

### Finding 5: two "bad control" traps, measured

| Mistake | Truth | Result | Lesson |
|---|---|---|---|
| Regular price, with recent sales as controls | −0.5 | −0.23 / −0.33 | Recent sales already contain a permanent price change, so controlling for them **hides half the effect** |
| Post-promotion dip, with last week's raw sales as a control | −15% | −34.7% / −38.6% | Last week's sales were boosted by the promotion, so using them raw **doubles the dip**. Fix: remove last week's promotion boost first |

**Rule used throughout the project:** a control must have happened *before* the cause and must *not* have been changed by it.

---

## Limitations so far
- The simulator is a simplified world; passing it is necessary, not sufficient, for trusting results on real data.
- DML removes only confounders that are observed.
- The 30% cannibalization share is an assumption for testing.
- Flip-point analysis uses price, margin and elasticity only; the dip and cannibalization enter the profit formula in Stage 9.

---

## Project structure
```
configs/config.yaml     all settings and pre-registered targets
src/                    simulator, estimators, stress test, analyses
reports/                result tables (CSV) and figures
data/raw, data/processed   real data (not uploaded; see below)
notebooks/, api/, tests/   later stages
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python -m src.simulator                    # look at one fake dataset
python -m src.stress_test --repeats 3      # quick stress test (full: no --repeats, ~1 hour)
python -m src.stage1_analysis              # flip point + calibrated intervals
python -m src.recovery_checks              # recovery checks (~10-15 min)
```

## Data
Real data: dunnhumby *Breakfast at the Frat* (download from dunnhumby's Source Files page). Raw data is not redistributed in this repository.
