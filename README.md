# yield-curve-starter

**Yield curve bootstrap + PCA hedging.** Build the curve every rates trade depends on, then find out
what actually moves it.

You write the bootstrap for SOFR, ESTR, EURIBOR, MIBOR and US Treasury curves, a tested rule for
**which curve to use for which job**, a PCA of real Treasury moves, and a 7y swap hedge that you
judge on days the model has not seen.

Why it gets interviews: almost every quant, risk and treasury role touches a discount curve, and
the first follow-up question is nearly always "which one, and why?" A repository that prices the
cost of the wrong answer, and shows which hedge survives out of sample, gives you something concrete
to talk about.

## Start

1. Click **Use this template**, then clone your copy.
2. Install and check the provided tests:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -m "not pending"     # the provided code: passes from day one
pytest -m m1                # your first milestone: fails until you write it
```

3. Work through [MILESTONES.md](MILESTONES.md). Every function to write raises
   `NotImplementedError("Milestone Mx: ...")` and has a docstring with the maths.

## What you get

- The package layout, the public API and docstrings; conventions, holiday calendars and data loading.
- 137 tests in eight milestones, plus reference zero rates from QuantLib to check your curves against.
- A market snapshot for 18 December 2026. **Treasury yields are real** (Federal Reserve H.15). **Swap,
  futures, basis and spread quotes are illustrative**: do not present them as market history.
- `scripts/get_history.py`, which downloads real Treasury yields from FRED (public, no key). Milestones 7
  and 8 use them; their tests run on simulated data, plus two checks on the real file once you have it.

Tests for unfinished milestones are marked `pending` and skipped by CI. List a milestone in
`[tool.ycurve] completed_milestones` when it passes.

## Licence

MIT. What you build is yours.

---

*A Tailwise Risk project. Want the full build pack: a detailed guide to each milestone, a chapter on which curve to use for
what, 25 interview questions with model answers, and common mistakes? → [Get the Build Pack](https://topmate.io/darshan_ahire)*
