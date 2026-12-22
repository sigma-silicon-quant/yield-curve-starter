"""Which curve for which job.

A curve is an answer to a question, so the question has to come first. :func:`choose` should
encode the decision in the order a desk asks it:

1. *Why* are you discounting? Regulation or accounting may name the curve for you.
2. *What does the cash flow depend on?* That index gets its own projection curve.
3. *What does the money earn while you wait?* The interest paid on the collateral, or your own
   funding cost if there is none, sets the discount curve.

The names returned are keys, not curve objects; :data:`CURVES` says what each one is.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Purpose(Enum):
    """Why the present value is needed."""

    DERIVATIVE_PV = "mark a derivative to market"
    BOND_RELATIVE_VALUE = "find rich and cheap government bonds"
    CREDIT_BOND = "price a corporate bond or measure its spread"
    BOND_FORWARD = "carry a bond or price a bond forward or future"
    LOAN_PRICING = "transfer-price a loan inside a bank (FTP)"
    IRRBB_EVE = "banking-book economic value (IRRBB)"
    FRTB_GIRR = "interest rate sensitivities for FRTB"
    PENSION = "defined-benefit pension liability"
    INSURANCE_IFRS17 = "insurance contract liability under IFRS 17"
    INSURANCE_SOLVENCY2 = "insurance technical provisions under Solvency II"


class Collateral(Enum):
    """How the trade is margined."""

    CLEARED = "cleared at a CCP"
    CASH_CSA = "bilateral, daily cash collateral"
    NONE = "uncollateralised"


#: Overnight risk-free rate and curve key per currency.
OIS = {"USD": "USD-SOFR", "EUR": "EUR-ESTR", "GBP": "GBP-SONIA", "INR": "INR-MIBOR-OIS"}
GOVERNMENT = {"USD": "USD-TREASURY", "EUR": "EUR-BUND", "GBP": "GBP-GILT", "INR": "INR-GSEC"}

CURVES = {
    "USD-SOFR": "SOFR OIS: secured overnight repo on Treasuries",
    "EUR-ESTR": "ESTR OIS: unsecured overnight borrowing by euro-area banks",
    "GBP-SONIA": "SONIA OIS: unsecured overnight sterling",
    "INR-MIBOR-OIS": "MIBOR OIS: overnight call money (SORR is the new secured alternative)",
    "EUR-EURIBOR6M": "6M EURIBOR projection curve, stripped with ESTR discounting",
    "EUR-EURIBOR3M": "3M EURIBOR projection curve, stripped with ESTR discounting",
    "USD-TERM-SOFR": "CME Term SOFR projection curve",
    "USD-TREASURY": "Treasury zero curve from par yields or a fitted bond curve",
    "EUR-BUND": "German government zero curve",
    "GBP-GILT": "Gilt zero curve",
    "INR-GSEC": "Government of India zero curve (FBIL par yields and ZCYC)",
    "REPO": "repo rate for the specific bond (general collateral, or special)",
    "BANK-FUNDING": "OIS plus the bank's own term funding spread",
    "AA-CORPORATE": "high-quality corporate bond yields matched to currency and term",
    "EIOPA-RFR": "prescribed EIOPA risk-free term structure",
}


@dataclass(frozen=True)
class Request:
    """What you are about to discount.

    Attributes:
        purpose: why.
        currency: currency of the cash flows.
        index: floating index the cash flows depend on, e.g. ``"EURIBOR6M"``; ``None`` if fixed.
        collateral: margining (derivatives only).
        collateral_currency: currency of the cash collateral; defaults to ``currency``.
        deep_corporate_market: for pensions, whether a deep market in high-quality corporate
            bonds exists in the currency.
    """

    purpose: Purpose
    currency: str = "USD"
    index: str | None = None
    collateral: Collateral = Collateral.CLEARED
    collateral_currency: str | None = None
    deep_corporate_market: bool = True


@dataclass(frozen=True)
class CurveChoice:
    """The answer: discount curve, projection curve, adjustments on top, and the reason."""

    discount: str
    projection: str | None
    adjustments: tuple[str, ...]
    why: str


def projection_curve(currency: str, index: str | None) -> str | None:
    """The curve that forecasts a floating index: always the index's own."""
    raise NotImplementedError("Milestone M6: projection_curve")


def choose(r: Request) -> CurveChoice:
    """Return the curve set for a request.

    Raises:
        ValueError: for an unsupported currency or a discontinued or mismatched index.
    """
    raise NotImplementedError("Milestone M6: choose")
