"""Human-readable risk reason formatting from LightGBM pred_contrib values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from inspectfirst.features.build import FEATURE_NAMES


def _format_feature_reason(feature: str, value: Any) -> str:
    """Render a single feature value as a plain-English risk factor sentence."""
    is_missing = value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value)

    if feature == "last_result":
        val = str(value) if not is_missing else "other"
        if val == "fail":
            return "Failed its last inspection"
        if val == "conditions":
            return "Passed its last inspection only with conditions"
        if val == "pass":
            return "Most recent prior inspection outcome was Pass"
        return "No prior Pass/Fail outcome on record"

    if feature == "days_since_last_routine":
        if is_missing:
            return "No prior routine (Canvass) inspection on record"
        return f"{int(round(float(value)))} days since the last routine inspection"

    if feature == "days_since_last_inspection":
        if is_missing:
            return "No prior inspection date on record"
        return f"{int(round(float(value)))} days since the last inspection of any type"

    if feature == "prior_fail_rate_smoothed":
        pct = float(value) * 100.0 if not is_missing else 0.0
        return f"Smoothed historical fail rate is {pct:.1f}%"

    if feature == "prior_fails":
        cnt = int(value) if not is_missing else 0
        noun = "inspection" if cnt == 1 else "inspections"
        return f"{cnt} prior failed {noun} on record"

    if feature == "violations_last":
        if is_missing:
            return "No prior violation count recorded"
        cnt = int(round(float(value)))
        noun = "violation" if cnt == 1 else "violations"
        return f"{cnt} {noun} cited on the most recent inspection with violations"

    if feature == "days_since_last_fail":
        if is_missing:
            return "No prior failed inspection on record"
        return f"{int(round(float(value)))} days since its most recent failure"

    if feature == "fails_365d":
        cnt = int(value) if not is_missing else 0
        noun = "failure" if cnt == 1 else "failures"
        return f"{cnt} {noun} in the last 365 days"

    if feature == "complaints_365d":
        cnt = int(value) if not is_missing else 0
        noun = "complaint" if cnt == 1 else "complaints"
        return f"{cnt} {noun} recorded in the last 365 days"

    if feature == "reinspections_365d":
        cnt = int(value) if not is_missing else 0
        noun = "re-inspection" if cnt == 1 else "re-inspections"
        return f"{cnt} {noun} in the last 365 days"

    if feature == "risk_level":
        lvl = int(value) if not is_missing else 0
        labels = {1: "Risk 1 (High)", 2: "Risk 2 (Medium)", 3: "Risk 3 (Low)"}
        return f"Assigned CDPH risk category {labels.get(lvl, 'Unassigned/All')}"

    if feature == "facility_group":
        grp = str(value) if not is_missing else "other"
        return f"Facility category is '{grp}'"

    if feature == "establishment_age_days":
        if is_missing:
            return "Establishment inspection history length unknown"
        years = float(value) / 365.25
        return f"Observed inspection history spans {years:.1f} years"

    if feature == "prior_inspections":
        cnt = int(value) if not is_missing else 0
        return f"{cnt} total prior inspections recorded"

    if feature == "prior_routine":
        cnt = int(value) if not is_missing else 0
        return f"{cnt} prior routine (Canvass) inspections recorded"

    if feature == "month":
        m = int(value) if not is_missing else 1
        return f"Seasonal inspection timing (month {m})"

    if feature == "day_of_week":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        idx = int(value) if not is_missing and 0 <= int(value) < 7 else 0
        return f"Scheduled weekday context ({days[idx]})"

    return f"{feature}: {value}"


def top_reasons_for_row(
    feature_row: pd.Series,
    contrib_row: np.ndarray,
    top_n: int = 3,
) -> list[str]:
    """Select the top `top_n` positive LightGBM contributions as plain-English sentences.

    Falls back to highest-magnitude contributions if fewer than `top_n` are positive.
    """
    pairs = list(zip(FEATURE_NAMES, contrib_row.tolist(), strict=True))
    positive = sorted(
        [(f, c) for f, c in pairs if c > 0.0],
        key=lambda item: (-item[1], item[0]),
    )
    chosen = [f for f, _ in positive[:top_n]]

    if len(chosen) < top_n:
        remaining = sorted(
            [(f, c) for f, c in pairs if f not in chosen],
            key=lambda item: (-abs(item[1]), -item[1], item[0]),
        )
        chosen.extend(f for f, _ in remaining[: top_n - len(chosen)])

    return [_format_feature_reason(f, feature_row[f]) for f in chosen[:top_n]]


def build_reasons_batch(
    features_df: pd.DataFrame,
    contribs: np.ndarray,
    top_n: int = 3,
) -> list[list[str]]:
    """Build reason lists for every row in `features_df`."""
    results: list[list[str]] = []
    for idx in range(len(features_df)):
        results.append(top_reasons_for_row(features_df.iloc[idx], contribs[idx], top_n=top_n))
    return results
