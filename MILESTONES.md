# Milestones

Work in order. Run the tests for one milestone with `pytest -m m1` (then `m2`, ...). When they pass,
add the milestone to `completed_milestones` in `pyproject.toml` and CI will hold you to it. Each
milestone's tests need only that milestone and the earlier ones.

Never loosen a tolerance to get a test through. A failing test here is usually a convention.

## M1: conventions and the curve object

**Write:** `year_fraction`, business-day rolling, `schedule`, log-linear interpolation, zero and
forward rates, a curve with a spread on top.

**Done when**
- Day counts match the worked cases, including 31sts and leap years.
- Modified following never leaves the month; schedules roll from the unadjusted date.
- A flat curve gives the same rate at every maturity, in every compounding.
- A simple forward is consistent with the discount factors at both ends.

**Show:** interest on 100m at 3% under each day count; one discount factor quoted three ways.

## M2: the SOFR curve

**Write:** deposits, OIS with a payment lag, 3M SOFR futures with convexity, the sequential and the
global bootstrap.

**Done when**
- Every quote reprices to better than 1e-8 bp.
- The two solvers give the same curve.
- SOFR, ESTR and MIBOR zero rates match the QuantLib values in `tests/data/` to 1e-4 bp.
- The convexity formula agrees with a Ho-Lee simulation within 3 standard errors.

**Show:** the node table; zero and forward rates on one chart; convexity by contract.

## M3: interpolation

**Write:** linear zero, cubic on ln P, monotone convex (Hagan and West, 2006).

**Done when**
- All schemes pass through the nodes and reprice every quote.
- The forward is the derivative of the integral you interpolate.
- Monotone convex keeps forwards non-negative on inputs where the spline does not.

**Show:** four forward curves from the same quotes; an unquoted 8y swap rate under each scheme.

## M4: multi-curve and collateral

**Write:** the 6M EURIBOR swap with separate projection and discount curves; the cross-currency
basis swap.

**Done when**
- EURIBOR swaps reprice with ESTR discounting and match QuantLib.
- You can show a swap that both a single-curve and a dual-curve set-up price at zero, and a second
  swap on which they disagree.
- Discounting EUR at ESTR gives a fair basis of exactly zero.

**Show:** ESTR and EURIBOR forwards for the same periods; the PV effect of the collateral currency.

## M5: the Treasury curve

**Write:** the par-yield bootstrap, bond price, yield, accrued and Z-spread, the
Nelson-Siegel-Svensson fit.

**Done when**
- The real par yields for 18 December 2026 reprice.
- Your NSS fit recovers a known NSS curve to 0.05bp and finds a bond that is 12bp cheap.

**Show:** par, zero and forward curves together. Explain the shape between 10 and 20 years.

## M6: which curve for what, and risk

**Write:** `projection_curve`, `choose`, par-quote and zero-bucket DV01, the Basel IRRBB shocks.

**Done when**
- `choose` returns the right discount and projection curve for all the listed requests, refuses
  LIBOR, and refuses an index in the wrong currency. The reason (`why`) is yours to write.
- A par swap's risk sits entirely on its own quote.
- Zero buckets add up to the parallel DV01; the Jacobian and bump-and-rebuild agree.

**Show:** a table of what the wrong curve costs on five positions of your choice.

## M7: what moves the curve

**Write:** daily changes in basis points, PCA by eigen-decomposition of the covariance matrix.
Download the real history first: `python scripts/get_history.py`.

**Done when**
- Loadings are orthonormal, variances sum to the total, and the result matches statsmodels.
- On simulated data with three known factors you get the same three back, signs included.
- On the real history PC1 is a level, PC2 changes sign once and PC3 twice.

**Show:** the variance shares for the whole period and for three sub-periods; the three loadings on
one chart.

## M8: hedge a 7y swap with 2y, 5y and 10y

**Write:** a vectorised par bootstrap, swap PV, key-rate DV01, the hedge solver, and a walk-forward
test of DV01, key-rate, PCA and regression hedges.

**Done when**
- Key rates sum to the parallel DV01, and a hedge zeroes every exposure it targets.
- A DV01 hedge fails on a steepening and the key-rate hedge does not.
- In a world with exactly three factors the three-factor hedge is near perfect.
- Changing the future does not change today's hedge. This is the test that matters most.

**Show:** residual P&L out of sample for each hedge, by year; the hedge notionals over time; one
paragraph on the worst period and why it happened.
