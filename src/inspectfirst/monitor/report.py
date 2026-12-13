"""Monitoring orchestrator: drift, shadow performance, alerts, history CSV, and index HTML."""

from __future__ import annotations

import html
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inspectfirst.config import Settings
from inspectfirst.features.build import FEATURE_NAMES, build_features
from inspectfirst.logs import get_logger
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.monitor.alerts import evaluate_alerts, load_monitoring_history
from inspectfirst.monitor.drift import compute_data_drift, compute_score_psi
from inspectfirst.monitor.performance import (
    compute_data_health,
    compute_served_followup,
    compute_shadow_evaluation,
)
from inspectfirst.serve.pool import get_candidate_pool, rank_pool

logger = get_logger(__name__)

HISTORY_COLUMNS: tuple[str, ...] = (
    "date",
    "freshness_days",
    "rows_first_seen_7d",
    "quarantine_rate",
    "schema_changed",
    "drift_share",
    "pool_drift_share",
    "score_psi",
    "pool_score_psi",
    "mean_score",
    "shadow_n_rows",
    "shadow_base_fail_rate",
    "shadow_pr_auc",
    "shadow_lift_at_10",
    "shadow_brier_score",
    "b0_pr_auc",
    "b0_lift_at_10",
    "champion_beats_b0",
    "alerts_count",
    "critical_alerts_count",
    "warning_alerts_count",
    "served_licenses",
    "served_inspected_share",
    "served_fail_rate",
)


def _plot_monitoring_trends(history_df: pd.DataFrame, out_path: Path) -> Path:
    """Render matplotlib trend chart of shadow PR-AUC and feature drift share."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recent = history_df.tail(30).copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    x = np.arange(len(recent))
    labels = recent["date"].astype(str).tolist() if "date" in recent.columns else []

    if not recent.empty:
        pr_auc = pd.to_numeric(recent.get("shadow_pr_auc"), errors="coerce")
        b0_pr = pd.to_numeric(recent.get("b0_pr_auc"), errors="coerce")
        drift = pd.to_numeric(recent.get("drift_share"), errors="coerce")

        ax1.plot(x, pr_auc, marker="o", linewidth=1.8, label="Champion Shadow PR-AUC")
        ax1.plot(x, b0_pr, marker="s", linestyle="--", linewidth=1.4, label="B0 Shadow PR-AUC")
        ax2.plot(
            x, drift, marker="o", color="#d95f02", linewidth=1.8, label="Drifted Feature Share"
        )

    ax1.set_ylabel("PR-AUC")
    ax1.set_title("InspectFirst Monitoring Trends (Last 30 Runs)")
    ax1.grid(alpha=0.25)
    if not recent.empty:
        ax1.legend(loc="best")

    ax2.set_ylabel("Drift Share")
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.25)
    if not recent.empty:
        ax2.legend(loc="best")
        step = max(1, len(labels) // 10)
        tick_idx = x[::step]
        ax2.set_xticks(tick_idx)
        ax2.set_xticklabels([labels[i] for i in tick_idx], rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _fmt_cell(val: Any, decimals: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return html.escape(str(val))


def build_monitoring_index(history_df: pd.DataFrame, monitoring_dir: Path) -> Path:
    """Build `reports/monitoring/index.html` and `trend.png` for the last 30 runs."""
    trend_path = monitoring_dir / "trend.png"
    _plot_monitoring_trends(history_df, trend_path)

    last_30 = history_df.tail(30).iloc[::-1].copy()
    rows_html: list[str] = []
    for row in last_30.itertuples(index=False):
        run_date = html.escape(str(getattr(row, "date", "")))
        alerts_cnt = int(getattr(row, "alerts_count", 0) or 0)
        badge_style = "color:#b91c1c;font-weight:bold;" if alerts_cnt > 0 else "color:#15803d;"
        rows_html.append(
            "<tr>"
            f"<td><a href='{run_date}/summary.json'>{run_date}</a></td>"
            f"<td>{_fmt_cell(getattr(row, 'freshness_days', None), 0)}</td>"
            f"<td>{_fmt_cell(getattr(row, 'drift_share', None))}</td>"
            f"<td>{_fmt_cell(getattr(row, 'score_psi', None))}</td>"
            f"<td>{_fmt_cell(getattr(row, 'shadow_pr_auc', None))}</td>"
            f"<td>{_fmt_cell(getattr(row, 'shadow_lift_at_10', None))}</td>"
            f"<td style='{badge_style}'>{alerts_cnt}</td>"
            f"<td>"
            f"<a href='{run_date}/drift_recent.html'>recent</a> | "
            f"<a href='{run_date}/drift_pool.html'>pool</a> | "
            f"<a href='{run_date}/alerts.json'>alerts</a>"
            "</td>"
            "</tr>"
        )

    table_body = "\n".join(rows_html) if rows_html else "<tr><td colspan='8'>No runs yet.</td></tr>"
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>InspectFirst Monitoring Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; }}
    h1 {{ margin-bottom: 0.25rem; }}
    p.sub {{ color: #4b5563; margin-top: 0; }}
    img.trend {{ max-width: 100%; border: 1px solid #e5e7eb; margin: 1rem 0 1.5rem 0; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 0.5rem 0.65rem; text-align: left; }}
    th {{ background: #f9fafb; }}
  </style>
</head>
<body>
  <h1>InspectFirst Monitoring</h1>
  <p class="sub">
    Last {min(30, len(history_df))} runs &mdash; data health, drift, shadow evaluation, and alerts.
  </p>
  <img class="trend" src="trend.png" alt="Shadow PR-AUC and Drift Share Trends" />
  <table>
    <thead>
      <tr>
        <th>Date</th>
        <th>Freshness (d)</th>
        <th>Drift Share</th>
        <th>Score PSI</th>
        <th>Shadow PR-AUC</th>
        <th>Top-10% Lift</th>
        <th>Alerts</th>
        <th>Reports</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>
</body>
</html>
"""
    index_path = monitoring_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return index_path


def _write_top_k_csv(
    history_df: pd.DataFrame,
    predictor: ChampionPredictor,
    cfg: Settings,
    as_of_date: str,
    out_path: Path,
    top_k: int = 50,
) -> Path:
    items, _ = rank_pool(
        history_df,
        predictor,
        cfg,
        as_of_date=as_of_date,
        k=top_k,
        explore=0.0,
    )
    cols = [
        "rank",
        "license",
        "dba_name",
        "address",
        "zip",
        "facility_type",
        "risk",
        "score",
        "selection",
        "reasons",
    ]
    rows = [
        {
            "rank": it["rank"],
            "license": it["license"],
            "dba_name": it["dba_name"],
            "address": it["address"],
            "zip": it["zip"],
            "facility_type": it["facility_type"],
            "risk": it["risk"],
            "score": it["score"],
            "selection": it["selection"],
            "reasons": "; ".join(it.get("reasons") or []),
        }
        for it in items
    ]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out_path, index=False)
    return out_path


def _append_github_output(alert_count: int) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not gh_out:
        return
    gh_path = Path(gh_out)
    gh_path.parent.mkdir(parents=True, exist_ok=True)
    with gh_path.open("a", encoding="utf-8") as fh:
        fh.write(f"alerts={int(alert_count)}\n")


def run_monitoring(
    cfg: Settings,
    date: str | None = None,
    simulate_alert: bool = False,
    check_schema: bool = False,
    *,
    model_dir: Path | None = None,
    processed_path: Path | None = None,
    log_dir: Path | None = None,
    schema_checker: Callable[[], tuple[list[str], bool]] | None = None,
) -> dict[str, Any]:
    """Run full monitoring pipeline for date `D` and write reports, history, and index."""
    resolved_date = date or datetime.now(UTC).strftime("%Y-%m-%d")
    resolved_date = pd.Timestamp(datetime.strptime(resolved_date, "%Y-%m-%d").date()).strftime(
        "%Y-%m-%d"
    )

    resolved_model_dir = model_dir or (cfg.paths.artifacts_dir / "champion")
    resolved_data_path = processed_path or (
        cfg.paths.data_dir / "processed" / "inspections.parquet"
    )
    resolved_log_dir = log_dir or cfg.paths.logs_dir

    if not resolved_model_dir.exists():
        raise FileNotFoundError(f"Champion model directory not found: {resolved_model_dir}")
    if not resolved_data_path.exists():
        raise FileNotFoundError(f"Processed inspections not found: {resolved_data_path}")

    predictor = ChampionPredictor.from_dir(resolved_model_dir)
    ref_path = resolved_model_dir / "reference_sample.parquet"
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference sample not found: {ref_path}")
    ref_df = pd.read_parquet(ref_path)
    ref_features_df = ref_df[list(FEATURE_NAMES)].copy()
    ref_scores = ref_df["score"].to_numpy(dtype=float)

    history_df = pd.read_parquet(resolved_data_path)
    if not history_df.empty and "inspection_date" in history_df.columns:
        history_df["inspection_date"] = pd.to_datetime(history_df["inspection_date"])
        if getattr(history_df["inspection_date"].dt, "tz", None) is not None:
            history_df["inspection_date"] = history_df["inspection_date"].dt.tz_localize(None)

    monitoring_dir = cfg.paths.reports_dir / "monitoring"
    run_dir = monitoring_dir / resolved_date
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data health
    data_health = compute_data_health(
        history_df,
        resolved_date,
        cfg.paths.reports_dir,
        check_schema=check_schema,
        schema_checker=schema_checker,
        socrata_cfg=cfg.socrata,
    )

    # 2. Shadow evaluation (delayed labels)
    shadow_perf, recent_features_df, recent_scores = compute_shadow_evaluation(
        history_df, predictor, cfg, resolved_date
    )

    # 3. Candidate pool features + top-k CSV
    pool_df = get_candidate_pool(
        history_df,
        as_of_date=resolved_date,
        pool_cfg=cfg.pool,
        routine_type=cfg.labels.routine_type,
    )
    if pool_df.empty:
        pool_features_df = build_features(
            history_df,
            pd.DataFrame(columns=["license_", "as_of_date"]),
            predictor.feature_cfg,
        )
        pool_scores = np.array([], dtype=float)
    else:
        pool_reqs = pd.DataFrame(
            {
                "license_": pool_df["license_"].astype("int64").values,
                "as_of_date": [resolved_date] * len(pool_df),
            }
        )
        pool_features_df = build_features(history_df, pool_reqs, predictor.feature_cfg)
        pool_scores = predictor.predict_proba(pool_features_df)

    top_k_path = _write_top_k_csv(
        history_df,
        predictor,
        cfg,
        resolved_date,
        run_dir / "top_k.csv",
        top_k=50,
    )

    # 4. Evidently data drift reports (recent labelled window + today's candidate pool)
    recent_drift = compute_data_drift(
        recent_features_df,
        ref_features_df,
        run_dir / "drift_recent.html",
    )
    pool_drift = compute_data_drift(
        pool_features_df,
        ref_features_df,
        run_dir / "drift_pool.html",
    )

    # 5. Prediction score PSI
    recent_score_psi = (
        compute_score_psi(ref_scores, recent_scores) if len(recent_scores) > 0 else None
    )
    pool_score_psi = compute_score_psi(ref_scores, pool_scores) if len(pool_scores) > 0 else None
    primary_drift_share = (
        float(recent_drift["drift_share"])
        if recent_drift["status"] == "ok"
        else float(pool_drift["drift_share"])
    )
    primary_score_psi = recent_score_psi if recent_score_psi is not None else pool_score_psi
    mean_score = (
        round(float(np.mean(recent_scores)), 6)
        if len(recent_scores) > 0
        else (round(float(np.mean(pool_scores)), 6) if len(pool_scores) > 0 else None)
    )
    pool_mean_score = round(float(np.mean(pool_scores)), 6) if len(pool_scores) > 0 else None

    drift_payload = {
        "date": resolved_date,
        "drift_share": primary_drift_share,
        "score_psi": primary_score_psi,
        "mean_score": mean_score,
        "pool_mean_score": pool_mean_score,
        "recent_score_psi": recent_score_psi,
        "pool_score_psi": pool_score_psi,
        "recent": recent_drift,
        "pool": pool_drift,
    }
    drift_json_path = run_dir / "drift.json"
    drift_json_path.write_text(json.dumps(drift_payload, indent=2), encoding="utf-8")

    # 6. Served-list follow-up (informational)
    served_followup = compute_served_followup(
        history_df, resolved_log_dir, resolved_date, lookback_days=60
    )

    # 7. Alerts (evaluate against previous history BEFORE appending current row)
    history_csv_path = monitoring_dir / "history.csv"
    prior_history_df = load_monitoring_history(history_csv_path)
    test_pr_auc_raw = predictor.metadata.get("metrics", {}).get("test", {}).get("pr_auc")
    test_pr_auc = float(test_pr_auc_raw) if test_pr_auc_raw is not None else None

    alerts = evaluate_alerts(
        data_health=data_health,
        drift_share=primary_drift_share,
        score_psi=primary_score_psi,
        shadow_performance=shadow_perf,
        test_pr_auc=test_pr_auc,
        alerts_cfg=cfg.monitoring.alerts,
        history_df=prior_history_df,
        current_date=resolved_date,
        simulate_alert=simulate_alert,
    )
    critical_cnt = sum(1 for a in alerts if a["severity"] == "critical")
    warning_cnt = sum(1 for a in alerts if a["severity"] == "warning")

    alerts_payload = {
        "date": resolved_date,
        "alert_count": len(alerts),
        "critical_count": critical_cnt,
        "warning_count": warning_cnt,
        "simulate_alert": bool(simulate_alert),
        "alerts": alerts,
    }
    alerts_json_path = run_dir / "alerts.json"
    alerts_json_path.write_text(json.dumps(alerts_payload, indent=2), encoding="utf-8")

    # 8. Summary JSON
    summary: dict[str, Any] = {
        "date": resolved_date,
        "model_version": str(predictor.metadata.get("model_version", "unknown")),
        "data_health": data_health,
        "drift": {
            "drift_share": primary_drift_share,
            "recent_drift_share": recent_drift["drift_share"],
            "pool_drift_share": pool_drift["drift_share"],
            "recent_drifted_columns": recent_drift["drifted_columns"],
            "pool_drifted_columns": pool_drift["drifted_columns"],
            "score_psi": primary_score_psi,
            "recent_score_psi": recent_score_psi,
            "pool_score_psi": pool_score_psi,
            "mean_score": mean_score,
            "pool_mean_score": pool_mean_score,
        },
        "shadow_performance": shadow_perf,
        "served_followup": served_followup,
        "alerts": alerts,
        "alert_count": len(alerts),
        "critical_count": critical_cnt,
        "warning_count": warning_cnt,
        "pool_size": int(len(pool_df)),
        "artifacts": {
            "run_dir": str(run_dir),
            "drift_recent_html": str(run_dir / "drift_recent.html"),
            "drift_pool_html": str(run_dir / "drift_pool.html"),
            "drift_json": str(drift_json_path),
            "alerts_json": str(alerts_json_path),
            "top_k_csv": str(top_k_path),
        },
    }
    summary_json_path = run_dir / "summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 9. Append row to history.csv and rebuild index.html + trend.png
    history_row = {
        "date": resolved_date,
        "freshness_days": data_health["freshness_days"],
        "rows_first_seen_7d": data_health["rows_first_seen_7d"],
        "quarantine_rate": data_health["quarantine_rate"],
        "schema_changed": data_health["schema_changed"],
        "drift_share": primary_drift_share,
        "pool_drift_share": pool_drift["drift_share"],
        "score_psi": primary_score_psi,
        "pool_score_psi": pool_score_psi,
        "mean_score": mean_score,
        "shadow_n_rows": shadow_perf["n_rows"],
        "shadow_base_fail_rate": shadow_perf["base_fail_rate"],
        "shadow_pr_auc": shadow_perf["pr_auc"],
        "shadow_lift_at_10": shadow_perf["lift_at_10"],
        "shadow_brier_score": shadow_perf["brier_score"],
        "b0_pr_auc": shadow_perf["b0_pr_auc"],
        "b0_lift_at_10": shadow_perf["b0_lift_at_10"],
        "champion_beats_b0": shadow_perf["champion_beats_b0"],
        "alerts_count": len(alerts),
        "critical_alerts_count": critical_cnt,
        "warning_alerts_count": warning_cnt,
        "served_licenses": served_followup["served_licenses"],
        "served_inspected_share": served_followup["inspected_share"],
        "served_fail_rate": served_followup["fail_rate"],
    }
    new_row_df = pd.DataFrame([history_row], columns=list(HISTORY_COLUMNS))
    updated_history = (
        pd.concat([prior_history_df, new_row_df], ignore_index=True)
        if not prior_history_df.empty
        else new_row_df
    )
    updated_history.to_csv(history_csv_path, index=False)
    index_path = build_monitoring_index(updated_history, monitoring_dir)
    summary["artifacts"]["history_csv"] = str(history_csv_path)
    summary["artifacts"]["index_html"] = str(index_path)

    _append_github_output(len(alerts))
    logger.info(
        "Monitoring complete for %s: freshness=%s, drift_share=%.3f, psi=%s, "
        "shadow_pr_auc=%s, alerts=%d",
        resolved_date,
        data_health["freshness_days"],
        primary_drift_share,
        primary_score_psi,
        shadow_perf["pr_auc"],
        len(alerts),
    )
    return summary
