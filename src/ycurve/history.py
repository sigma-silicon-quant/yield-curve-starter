"""Real history of the US Treasury par curve (Federal Reserve H.15, from FRED).

FRED serves the constant-maturity series ``DGS1`` ... ``DGS30`` as CSV without a key. Yields are
in percent and rounded to one basis point, which matters for small residuals: see
``ROUNDING_STD_BP``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Tenors in years.
HISTORY_TENORS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
#: Treasury had no 7-year note for years and auctioned the first new one on 26 February 2009. The
#: published 7y yield jumps 30bp that day while its neighbours barely move, so start there.
START, END = "2009-02-26", "2026-12-18"
HISTORY_FILE = Path("data/history/treasury_par.csv")

#: Standard deviation of a daily change caused only by rounding both ends to 1bp.
ROUNDING_STD_BP = float(np.sqrt(2.0 / 12.0))


def download_history(path: Path, start: str = START, end: str = END) -> pd.DataFrame:
    """Fetch every tenor from FRED, drop days with a missing yield, and save to ``path``."""
    cols = []
    for t in HISTORY_TENORS:
        url = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS{t:.0f}&cosd={start}&coed={end}"
        )
        raw = pd.read_csv(url, index_col=0, parse_dates=True, na_values=["."])
        cols.append(raw.iloc[:, 0].rename(f"{t:.0f}"))
    out = pd.concat(cols, axis=1).dropna()
    out.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def load_history(path: Path) -> pd.DataFrame:
    """Par yields in percent: one row per business day, columns are tenors in years."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = pd.Index([float(c) for c in df.columns], name="tenor")
    return df


def yield_changes(levels: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Non-overlapping changes over ``horizon`` rows, in basis points.

    PCA needs changes, not levels: levels trend, so their covariance describes the path rates
    happened to take and not how the curve moves from one day to the next.
    """
    raise NotImplementedError("Milestone M7: yield_changes")
