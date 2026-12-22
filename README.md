# yield-curve-starter

A project template for building yield curves the way a rates desk does. You write the bootstrap for
SOFR, ESTR, EURIBOR, MIBOR and US Treasury curves, then the part most candidates skip: a tested rule
for **which curve to use for which job**.

Why it gets interviews: almost every quant, risk and treasury role touches a discount curve, and
the first follow-up question is nearly always "which one, and why?" A repository that prices the
cost of the wrong answer gives you something concrete to talk about.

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
- 117 tests in six milestones, plus reference zero rates from QuantLib to check your curves against.
- A market snapshot for 18 December 2026. **Treasury yields are real** (Federal Reserve H.15). **Swap,
  futures, basis and spread quotes are illustrative**: do not present them as market history.

Tests for unfinished milestones are marked `pending` and skipped by CI. List a milestone in
`[tool.ycurve] completed_milestones` when it passes.

## Licence

MIT. What you build is yours.

---

*Want the full build pack: a detailed guide to each milestone, a chapter on which curve to use for
what, 20 interview questions with model answers, common mistakes, and a code review? → <TOPMATE_LINK>*
