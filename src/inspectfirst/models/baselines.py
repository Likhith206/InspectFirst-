"""Rule-based baseline rankers B0 (status-quo proxy) and B1 (failure-history heuristic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

B0_LABEL = "B0 (status-quo proxy)"
B1_LABEL = "B1 (last-fail heuristic)"

_RISK_PRIORITY = {1: 3, 2: 2, 3: 1, 0: 0}


def score_b0(df: pd.DataFrame) -> np.ndarray:
    """Compute B0 status-quo proxy score.

    Orders by risk level (1 -> 2 -> 3 -> 0), then by days_since_last_routine
    descending with nulls first:
        score = priority * 100_000 + min(days, 99_999), null days -> 99_999.
    """
    priority = (
        pd.to_numeric(df["risk_level"], errors="coerce")
        .fillna(0)
        .astype(int)
        .map(lambda r: _RISK_PRIORITY.get(r, 0))
        .to_numpy(dtype=float)
    )
    days = (
        pd.to_numeric(df["days_since_last_routine"], errors="coerce")
        .fillna(99_999.0)
        .clip(lower=0.0, upper=99_999.0)
        .to_numpy(dtype=float)
    )
    return priority * 100_000.0 + days


def score_b1(df: pd.DataFrame) -> np.ndarray:
    """Compute B1 rule baseline score.

    Orders failed last time first, then prior_fail_rate_smoothed descending,
    then days_since_last_inspection descending.
    """
    failed_last = (df["last_result"].astype(str) == "fail").astype(float).to_numpy()
    rate = (
        pd.to_numeric(df["prior_fail_rate_smoothed"], errors="coerce")
        .fillna(0.0)
        .clip(0.0, 1.0)
        .to_numpy(dtype=float)
    )
    days = (
        pd.to_numeric(df["days_since_last_inspection"], errors="coerce")
        .fillna(99_999.0)
        .clip(0.0, 99_999.0)
        .to_numpy(dtype=float)
    )
    return failed_last * 10.0 + rate + days / 1_000_000.0
