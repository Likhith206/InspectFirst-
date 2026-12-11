"""Chicago-style capacity-constrained replay metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TIME_INVARIANCE_ASSUMPTION = (
    "Assumes each failing establishment's inspection outcome would remain identical "
    "if reached on the reassigned earlier slot within the window."
)


def compute_replay_metrics(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    window_days: int | None = None,
) -> dict[str, Any]:
    """Simulate slot reassignment within calendar months or fixed N-day windows.

    Within each window, actual inspection dates provide the fixed daily slots.
    Establishments are ordered by score descending (ties broken by inspection_id ascending)
    and mapped to the sorted slots in order.
    """
    if df.empty:
        return {
            "window": f"{window_days}d" if window_days else "month",
            "n_windows": 0,
            "n_failures": 0,
            "days_sooner_mean": 0.0,
            "days_sooner_median": 0.0,
            "days_sooner_std": 0.0,
            "first_half_fail_share": 0.0,
            "assumption": TIME_INVARIANCE_ASSUMPTION,
        }

    work = pd.DataFrame(
        {
            "inspection_id": pd.to_numeric(df["inspection_id"]).to_numpy(),
            "inspection_date": pd.to_datetime(df["inspection_date"]).to_numpy(),
            "label": pd.to_numeric(df["label"]).to_numpy(),
            "score": np.asarray(scores, dtype=float),
        }
    )

    if window_days is None:
        work["window_id"] = pd.to_datetime(work["inspection_date"]).dt.to_period("M").astype(str)
    else:
        min_dt = pd.to_datetime(work["inspection_date"]).min()
        day_offset = (pd.to_datetime(work["inspection_date"]) - min_dt).dt.days
        work["window_id"] = (day_offset // int(window_days)).astype(str)

    all_days_sooner: list[np.ndarray] = []
    first_half_hits = 0
    total_failures = 0

    for _, group in work.groupby("window_id", sort=True):
        n = len(group)
        if n == 0:
            continue
        slots = group.sort_values(["inspection_date", "inspection_id"])[
            "inspection_date"
        ].to_numpy()
        ranked = group.sort_values(
            ["score", "inspection_id"], ascending=[False, True], kind="mergesort"
        ).reset_index(drop=True)
        ranked["assigned_date"] = slots
        ranked["rank_idx"] = np.arange(n)

        failures = ranked.loc[ranked["label"] == 1]
        if failures.empty:
            continue

        actual_dt = pd.to_datetime(failures["inspection_date"])
        assigned_dt = pd.to_datetime(failures["assigned_date"])
        diff_days = (actual_dt - assigned_dt).dt.days.to_numpy(dtype=float)
        all_days_sooner.append(diff_days)
        first_half_hits += int((failures["rank_idx"] < (n / 2.0)).sum())
        total_failures += len(failures)

    if total_failures == 0:
        return {
            "window": f"{window_days}d" if window_days else "month",
            "n_windows": int(work["window_id"].nunique()),
            "n_failures": 0,
            "days_sooner_mean": 0.0,
            "days_sooner_median": 0.0,
            "days_sooner_std": 0.0,
            "first_half_fail_share": 0.0,
            "assumption": TIME_INVARIANCE_ASSUMPTION,
        }

    concat_days = np.concatenate(all_days_sooner)
    return {
        "window": f"{window_days}d" if window_days else "month",
        "n_windows": int(work["window_id"].nunique()),
        "n_failures": int(total_failures),
        "days_sooner_mean": round(float(np.mean(concat_days)), 4),
        "days_sooner_median": round(float(np.median(concat_days)), 4),
        "days_sooner_std": round(
            float(np.std(concat_days, ddof=1)) if len(concat_days) > 1 else 0.0, 4
        ),
        "first_half_fail_share": round(float(first_half_hits / total_failures), 4),
        "assumption": TIME_INVARIANCE_ASSUMPTION,
    }
