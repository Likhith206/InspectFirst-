"""Pandera schemas for Chicago food inspection data validation."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from inspectfirst.config import BBoxConfig

VALID_RESULTS: frozenset[str] = frozenset(
    {
        "Pass",
        "Fail",
        "Pass w/ Conditions",
        "Out of Business",
        "No Entry",
        "Not Ready",
        "Business Not Located",
    }
)

VALID_RISK_LEVELS: frozenset[str] = frozenset(
    {
        "Risk 1 (High)",
        "Risk 2 (Medium)",
        "Risk 3 (Low)",
        "All",
    }
)

MIN_INSPECTION_DATE = pd.Timestamp("2010-01-01")


def build_inspection_schema(
    bbox: BBoxConfig,
    max_date: pd.Timestamp | None = None,
) -> pa.DataFrameSchema:
    """Construct the Pandera DataFrameSchema for cleaned inspection records."""
    upper_date = max_date or (pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(days=1))

    return pa.DataFrameSchema(
        columns={
            "inspection_id": pa.Column(
                "Int64",
                nullable=False,
                checks=[pa.Check.gt(0)],
                coerce=True,
            ),
            "inspection_date": pa.Column(
                "datetime64[ns]",
                nullable=False,
                checks=[
                    pa.Check.ge(MIN_INSPECTION_DATE),
                    pa.Check.le(upper_date),
                ],
                coerce=True,
            ),
            "results": pa.Column(
                str,
                nullable=False,
                checks=[pa.Check.isin(VALID_RESULTS)],
                coerce=True,
            ),
            "risk": pa.Column(
                str,
                nullable=True,
                checks=[pa.Check.isin(VALID_RISK_LEVELS)],
                coerce=True,
            ),
            "latitude": pa.Column(
                "float64",
                nullable=True,
                checks=[pa.Check.in_range(bbox.lat[0], bbox.lat[1])],
                coerce=True,
            ),
            "longitude": pa.Column(
                "float64",
                nullable=True,
                checks=[pa.Check.in_range(bbox.lon[0], bbox.lon[1])],
                coerce=True,
            ),
        },
        strict=False,
        coerce=False,
    )
