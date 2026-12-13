"""Monitoring alert rule evaluation for data health, drift, and shadow performance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from inspectfirst.config import AlertsConfig


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    text = str(val).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _previous_run_lost_to_b0(
    history_df: pd.DataFrame | None,
    current_date: str,
) -> bool:
    """Return True if the latest prior run in monitoring history failed to beat B0."""
    if history_df is None or history_df.empty or "champion_beats_b0" not in history_df.columns:
        return False

    work = history_df
    if "date" in work.columns:
        prior = work.loc[work["date"].astype(str) != current_date]
        if prior.empty:
            return False
        work = prior

    last_val = _parse_bool(work["champion_beats_b0"].iloc[-1])
    return last_val is False


def load_monitoring_history(history_csv_path: Path) -> pd.DataFrame:
    """Load `reports/monitoring/history.csv` if present, else an empty DataFrame."""
    if not history_csv_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(history_csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def evaluate_alerts(
    *,
    data_health: dict[str, Any],
    drift_share: float | None,
    score_psi: float | None,
    shadow_performance: dict[str, Any],
    test_pr_auc: float | None,
    alerts_cfg: AlertsConfig,
    history_df: pd.DataFrame | None = None,
    current_date: str | None = None,
    simulate_alert: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate Critical and Warning monitoring rules and return structured alert dicts."""
    alerts: list[dict[str, Any]] = []
    resolved_date = current_date or str(data_health.get("as_of_date", ""))

    # 1. Critical: stale data
    freshness = data_health.get("freshness_days")
    if freshness is not None and int(freshness) > alerts_cfg.data_stale_days:
        alerts.append(
            {
                "rule": "data_stale_days",
                "severity": "critical",
                "value": int(freshness),
                "threshold": int(alerts_cfg.data_stale_days),
                "message": (
                    f"Data is {int(freshness)} days stale "
                    f"(threshold > {alerts_cfg.data_stale_days} days)."
                ),
            }
        )

    # 2. Critical: high quarantine rate
    q_rate = float(data_health.get("quarantine_rate", 0.0) or 0.0)
    if q_rate > alerts_cfg.quarantine_rate:
        alerts.append(
            {
                "rule": "quarantine_rate",
                "severity": "critical",
                "value": round(q_rate, 6),
                "threshold": float(alerts_cfg.quarantine_rate),
                "message": (
                    f"Latest pull quarantine rate {q_rate:.4f} exceeds "
                    f"threshold {alerts_cfg.quarantine_rate:.4f}."
                ),
            }
        )

    # 3. Critical: upstream schema change
    if bool(data_health.get("schema_changed", False)):
        alerts.append(
            {
                "rule": "schema_change",
                "severity": "critical",
                "value": True,
                "threshold": False,
                "message": (
                    f"Socrata schema change detected: "
                    f"{data_health.get('schema_error') or 'expected columns missing'}."
                ),
            }
        )

    # 4. Critical: shadow PR-AUC below ratio * champion test PR-AUC
    shadow_rows = int(shadow_performance.get("n_rows", 0) or 0)
    shadow_pr_auc = shadow_performance.get("pr_auc")
    if (
        shadow_rows > 0
        and shadow_pr_auc is not None
        and test_pr_auc is not None
        and float(test_pr_auc) > 0.0
    ):
        pr_floor = float(alerts_cfg.pr_auc_ratio_critical) * float(test_pr_auc)
        if float(shadow_pr_auc) < pr_floor:
            alerts.append(
                {
                    "rule": "pr_auc_ratio_critical",
                    "severity": "critical",
                    "value": round(float(shadow_pr_auc), 6),
                    "threshold": round(pr_floor, 6),
                    "message": (
                        f"Shadow PR-AUC {float(shadow_pr_auc):.4f} is below "
                        f"{alerts_cfg.pr_auc_ratio_critical:.2f}x test PR-AUC "
                        f"({pr_floor:.4f})."
                    ),
                }
            )

    # 5. Critical: two consecutive runs where champion failed to beat B0 on shadow window
    cur_beats_b0 = shadow_performance.get("champion_beats_b0")
    if (
        shadow_rows > 0
        and cur_beats_b0 is False
        and _previous_run_lost_to_b0(history_df, resolved_date)
    ):
        alerts.append(
            {
                "rule": "two_consecutive_b0_losses",
                "severity": "critical",
                "value": 2,
                "threshold": 2,
                "message": (
                    "Champion failed to beat B0 PR-AUC on the shadow window for two "
                    "consecutive monitoring runs."
                ),
            }
        )

    # 6. Warning: drifted-feature share
    if drift_share is not None and float(drift_share) > alerts_cfg.drift_share_warning:
        alerts.append(
            {
                "rule": "drift_share_warning",
                "severity": "warning",
                "value": round(float(drift_share), 6),
                "threshold": float(alerts_cfg.drift_share_warning),
                "message": (
                    f"Drifted feature share {float(drift_share):.4f} exceeds "
                    f"warning threshold {alerts_cfg.drift_share_warning:.4f}."
                ),
            }
        )

    # 7. Warning: score PSI
    if score_psi is not None and float(score_psi) > alerts_cfg.score_psi_warning:
        alerts.append(
            {
                "rule": "score_psi_warning",
                "severity": "warning",
                "value": round(float(score_psi), 6),
                "threshold": float(alerts_cfg.score_psi_warning),
                "message": (
                    f"Prediction score PSI {float(score_psi):.4f} exceeds "
                    f"warning threshold {alerts_cfg.score_psi_warning:.4f}."
                ),
            }
        )

    # 8. Warning: top-10% lift below threshold
    shadow_lift = shadow_performance.get("lift_at_10")
    if (
        shadow_rows > 0
        and shadow_lift is not None
        and float(shadow_lift) < alerts_cfg.lift_top10_warning
    ):
        alerts.append(
            {
                "rule": "lift_top10_warning",
                "severity": "warning",
                "value": round(float(shadow_lift), 6),
                "threshold": float(alerts_cfg.lift_top10_warning),
                "message": (
                    f"Shadow top-10% lift {float(shadow_lift):.4f} is below "
                    f"warning threshold {alerts_cfg.lift_top10_warning:.4f}."
                ),
            }
        )

    if simulate_alert:
        alerts.append(
            {
                "rule": "simulated_alert",
                "severity": "warning",
                "value": 1,
                "threshold": 0,
                "message": "Simulated alert triggered via --simulate-alert for pipeline testing.",
            }
        )

    return alerts
