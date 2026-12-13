"""Data validation and quarantine handling using Pandera."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa

from inspectfirst.config import Settings
from inspectfirst.data.clean import clean_inspections
from inspectfirst.data.schemas import build_inspection_schema
from inspectfirst.logs import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Structured result of validating an inspection dataset or batch."""

    passed: bool
    pull_date: str
    total_rows: int
    valid_rows: int
    quarantined_rows: int
    quarantine_rate: float
    max_quarantine_rate: float
    reasons_summary: dict[str, int]
    checks: dict[str, Any]
    quarantine_path: str | None
    report_path: str


def validate_dataframe(
    df: pd.DataFrame,
    cfg: Settings,
    pull_date: str | None = None,
    *,
    clean_first: bool = True,
    check_trailing_min_rows: bool = False,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationResult]:
    """Validate inspection rows against the Pandera schema and batch rules.

    Returns `(valid_df, rejected_df, ValidationResult)`.
    """
    resolved_date = pull_date or datetime.now(UTC).strftime("%Y-%m-%d")
    work_df = df.copy()
    if clean_first:
        work_df, _ = clean_inspections(work_df, bbox=cfg.validation.chicago_bbox)

    work_df = work_df.reset_index(drop=True)
    total_rows = len(work_df)
    checks: dict[str, Any] = {}

    if total_rows == 0:
        checks["non_empty"] = False
        result = ValidationResult(
            passed=False,
            pull_date=resolved_date,
            total_rows=0,
            valid_rows=0,
            quarantined_rows=0,
            quarantine_rate=0.0,
            max_quarantine_rate=cfg.validation.max_quarantine_rate,
            reasons_summary={"empty_dataset": 1},
            checks=checks,
            quarantine_path=None,
            report_path="",
        )
        if write_outputs:
            result.report_path = _write_validation_report(result, cfg.paths.reports_dir)
        return work_df, work_df.iloc[0:0].copy(), result

    checks["non_empty"] = True
    schema = build_inspection_schema(cfg.validation.chicago_bbox)

    reasons_by_idx: dict[int, list[str]] = {}
    schema_level_errors: list[str] = []

    try:
        schema.validate(work_df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        failure_cases = exc.failure_cases
        for row in failure_cases.itertuples(index=False):
            col = getattr(row, "column", None)
            chk = getattr(row, "check", None)
            idx = getattr(row, "index", None)
            msg = f"{col}:{chk}"
            if idx is None or pd.isna(idx):
                schema_level_errors.append(msg)
            else:
                try:
                    idx_int = int(idx)
                    reasons_by_idx.setdefault(idx_int, []).append(msg)
                except (TypeError, ValueError):
                    schema_level_errors.append(msg)

    if schema_level_errors:
        checks["schema_columns"] = False
        checks["schema_level_errors"] = sorted(set(schema_level_errors))
        rejected_df = work_df.copy()
        rejected_df["reason"] = "; ".join(sorted(set(schema_level_errors)))
        valid_df = work_df.iloc[0:0].copy()
    else:
        checks["schema_columns"] = True
        bad_indices = sorted(reasons_by_idx.keys())
        bad_mask = work_df.index.isin(bad_indices)
        valid_df = work_df.loc[~bad_mask].reset_index(drop=True)
        rejected_df = work_df.loc[bad_mask].copy()
        if not rejected_df.empty:
            rejected_df["reason"] = [
                "; ".join(sorted(set(reasons_by_idx[int(idx)]))) for idx in rejected_df.index
            ]
        rejected_df = rejected_df.reset_index(drop=True)

    quarantined_rows = len(rejected_df)
    valid_rows = len(valid_df)
    quarantine_rate = quarantined_rows / total_rows if total_rows > 0 else 0.0
    checks["quarantine_rate_ok"] = quarantine_rate <= cfg.validation.max_quarantine_rate

    if check_trailing_min_rows and not valid_df.empty:
        max_dt = pd.to_datetime(valid_df["inspection_date"]).max()
        cutoff = max_dt - pd.Timedelta(days=cfg.ingest.trailing_days)
        trailing_count = int((pd.to_datetime(valid_df["inspection_date"]) >= cutoff).sum())
        checks["trailing_window_rows"] = trailing_count
        checks["trailing_min_rows_ok"] = trailing_count >= cfg.validation.min_rows_trailing_window
    else:
        checks["trailing_min_rows_ok"] = True

    reasons_summary: dict[str, int] = {}
    if not rejected_df.empty and "reason" in rejected_df.columns:
        for reason, cnt in rejected_df["reason"].value_counts().items():
            reasons_summary[str(reason)] = int(cnt)

    quarantine_path_str: str | None = None
    if write_outputs and not rejected_df.empty:
        q_dir = cfg.paths.data_dir / "quarantine" / f"pull_date={resolved_date}"
        q_dir.mkdir(parents=True, exist_ok=True)
        q_path = q_dir / "rejected.parquet"
        rejected_df.to_parquet(q_path, index=False)
        quarantine_path_str = str(q_path)
        logger.warning("Quarantined %d invalid rows to %s", quarantined_rows, q_path)

    passed = bool(
        checks["non_empty"]
        and checks["schema_columns"]
        and checks["quarantine_rate_ok"]
        and checks["trailing_min_rows_ok"]
    )

    result = ValidationResult(
        passed=passed,
        pull_date=resolved_date,
        total_rows=int(total_rows),
        valid_rows=int(valid_rows),
        quarantined_rows=int(quarantined_rows),
        quarantine_rate=round(float(quarantine_rate), 6),
        max_quarantine_rate=float(cfg.validation.max_quarantine_rate),
        reasons_summary=reasons_summary,
        checks=checks,
        quarantine_path=quarantine_path_str,
        report_path="",
    )

    if write_outputs:
        result.report_path = _write_validation_report(result, cfg.paths.reports_dir)

    return valid_df, rejected_df, result


def _write_validation_report(result: ValidationResult, reports_dir: Path) -> str:
    """Persist validation JSON report under reports/validation/."""
    val_dir = reports_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    dated_path = val_dir / f"validation_{result.pull_date}.json"
    latest_path = val_dir / "latest_validation.json"

    payload = asdict(result)
    payload["report_path"] = str(dated_path)

    for path in (dated_path, latest_path):
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return str(dated_path)


def validate_file(
    cfg: Settings,
    input_path: Path | None = None,
) -> ValidationResult:
    """Validate an explicit Parquet file or the latest processed inspections table."""
    target = input_path or (cfg.paths.data_dir / "processed" / "inspections.parquet")
    if not target.exists():
        raise FileNotFoundError(f"Validation target does not exist: {target}")

    df = pd.read_parquet(target)
    is_processed_default = input_path is None
    _, _, result = validate_dataframe(
        df,
        cfg,
        clean_first=True,
        check_trailing_min_rows=is_processed_default,
        write_outputs=True,
    )
    return result
