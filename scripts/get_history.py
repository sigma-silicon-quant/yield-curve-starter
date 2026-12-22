"""Download the Treasury par-yield history from FRED (public data, no key needed)."""

from __future__ import annotations

from pathlib import Path

from ycurve.history import HISTORY_FILE, download_history

if __name__ == "__main__":
    df = download_history(Path(__file__).resolve().parents[1] / HISTORY_FILE)
    print(f"{len(df)} days, {df.index[0].date()} to {df.index[-1].date()}")
