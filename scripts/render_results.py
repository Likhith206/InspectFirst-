"""Render generated evaluation, slice, feature importance, and replay results into README.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"

MODEL_ORDER = ("B0", "B1", "M1", "M2")
REPLAY_MODEL_ORDER = (
    ("actual", "Actual historical order"),
    ("b0", "B0 (status-quo proxy)"),
    ("b1", "B1 (last-fail heuristic)"),
    ("lgbm", "M2 (LightGBM + Isotonic)"),
)


def _fmt_float(value: Any, decimals: int = 4) -> str:
    """Format a numeric value or return an em-dash when missing/None."""
    if value is None or value == "":
        return "—"
    return f"{float(value):.{decimals}f}"


def _fmt_pct(value: Any, decimals: int = 2) -> str:
    """Format a [0, 1] proportion as a percentage."""
    if value is None or value == "":
        return "—"
    return f"{float(value) * 100:.{decimals}f}%"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of row dicts."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _render_model_table(test_metrics: dict[str, Any], metadata: dict[str, Any]) -> list[str]:
    """Render the test-set model comparison table."""
    windows = test_metrics["windows"]
    models = test_metrics["models"]
    comp = test_metrics["comparison"]
    first_model = models[MODEL_ORDER[0]]

    lines = [
        "### Model Comparison (Held-Out Test Window)",
        "",
        (
            f"- **Champion version:** `v{metadata['model_version']}` "
            f"| **Test window:** `{windows['test_start']}` to `{windows['test_end']}` "
            f"(`n = {first_model['n_rows']:,}`, `{first_model['n_positives']:,}` fails, "
            f"base fail rate `{_fmt_pct(first_model['base_fail_rate'])}`)"
        ),
        (
            f"- **Data snapshot:** `data_max_date = {metadata['data_max_date']}`, "
            f"`data_end = {windows['data_end']}`, "
            f"`snapshot_hash = {str(metadata['snapshot_hash'])[:12]}...`"
        ),
        (
            f"- **Promotion bar check:** M2 PR-AUC gain over B0 = "
            f"`+{_fmt_float(comp['lgbm_pr_auc_gain_over_b0'], 4)}` "
            f"(minimum required `{_fmt_float(comp['min_gain_over_b0_pr_auc'], 2)}`, "
            f"`meets_promotion_bar = {comp['meets_promotion_bar']}`)"
        ),
        "",
        (
            "| Model | PR-AUC | ROC-AUC | Brier | Precision@10% | Lift@10% | "
            "Precision@20% | Lift@20% |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in MODEL_ORDER:
        m = models[key]
        lines.append(
            f"| {m['label']} | {_fmt_float(m['pr_auc'])} | {_fmt_float(m['roc_auc'])} | "
            f"{_fmt_float(m.get('brier_score'))} | {_fmt_pct(m['precision_at_10'])} | "
            f"{_fmt_float(m['lift_at_10'], 2)}x | {_fmt_pct(m['precision_at_20'])} | "
            f"{_fmt_float(m['lift_at_20'], 2)}x |"
        )
    lines.append("")
    return lines


def _render_replay_eval_section(test_metrics: dict[str, Any]) -> list[str]:
    """Render Chicago-style monthly and 14-day sensitivity replay metrics on test."""
    monthly = test_metrics["replay_monthly"]
    sens14 = test_metrics["replay_sensitivity_14d"]
    assumption = monthly["actual"]["assumption"]

    lines = [
        "### Chicago-Style Capacity Replay on Test",
        "",
        f"> **Time-invariance assumption:** {assumption}",
        "",
        "| Window | Ordering | Days Sooner Mean | Median | Std | First-Half Fail Share |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for window_label, block in (
        (f"Monthly ({monthly['actual']['n_windows']} windows)", monthly),
        (f"14-day sensitivity ({sens14['actual']['n_windows']} windows)", sens14),
    ):
        for key, display_name in REPLAY_MODEL_ORDER:
            row = block[key]
            lines.append(
                f"| {window_label} | {display_name} | "
                f"{_fmt_float(row['days_sooner_mean'], 2)} | "
                f"{_fmt_float(row['days_sooner_median'], 1)} | "
                f"{_fmt_float(row['days_sooner_std'], 2)} | "
                f"{_fmt_pct(row['first_half_fail_share'])} |"
            )

    lines.append("")
    return lines


def _render_slice_summary(slices_rows: list[dict[str, str]]) -> list[str]:
    """Render slice fairness summary from slices.csv."""
    flagged_count = sum(
        1 for r in slices_rows if str(r["flagged_gt_50pct"]).strip().lower() == "true"
    )
    p10_rows = sorted(slices_rows, key=lambda r: float(r["precision_at_10"]))
    min_row = p10_rows[0]
    max_row = p10_rows[-1]

    lines = [
        "### Slice Fairness Summary",
        "",
        (
            f"- **Evaluated slices (`n >= 200`):** `{len(slices_rows)}` slices "
            f"(`flagged_gt_50pct` count: `{flagged_count}`)"
        ),
        (
            f"- **Precision@10% range:** min `{_fmt_pct(min_row['precision_at_10'])}` "
            f"(`{min_row['slice_dim']}={min_row['slice_value']}`, `n={int(min_row['n_rows']):,}`) "
            f"to max `{_fmt_pct(max_row['precision_at_10'])}` "
            f"(`{max_row['slice_dim']}={max_row['slice_value']}`, `n={int(max_row['n_rows']):,}`)"
        ),
        "",
    ]
    return lines


def _render_feature_importance(fi_rows: list[dict[str, str]]) -> list[str]:
    """Render top 5 features by LightGBM gain and mean absolute pred_contrib."""
    by_gain = sorted(fi_rows, key=lambda r: float(r["gain"]), reverse=True)[:5]
    by_contrib = sorted(fi_rows, key=lambda r: float(r["mean_abs_contrib"]), reverse=True)[:5]

    lines = [
        "### Top 5 Features (LightGBM Gain & Mean |`pred_contrib`|)",
        "",
        (
            "| Rank | Feature (by Gain) | Gain | "
            "Feature (by Mean \\|contrib\\|) | Mean \\|contrib\\| |"
        ),
        "| ---: | --- | ---: | --- | ---: |",
    ]
    for rank, (g_row, c_row) in enumerate(zip(by_gain, by_contrib, strict=True), start=1):
        lines.append(
            f"| {rank} | `{g_row['feature']}` | {_fmt_float(g_row['gain'], 2)} | "
            f"`{c_row['feature']}` | {_fmt_float(c_row['mean_abs_contrib'], 4)} |"
        )
    lines.append("")
    return lines


def _pick_col(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    """Return the first column name present in row from candidates."""
    for name in candidates:
        if name in row and row[name] != "":
            return name
    return None


def _render_drift_replay_section(
    replay_metrics_path: Path,
    replay_alerts_path: Path,
    replay_summary_path: Path,
    replay_chart_path: Path,
) -> list[str]:
    """Render 2017-2021 drift replay summary if generated files exist, else a clear placeholder."""
    lines = ["### Drift Replay Experiment (2017–2021)", ""]

    if not replay_metrics_path.exists():
        lines.extend(
            [
                (
                    "> Replay report pending — run `uv run inspectfirst replay` to generate "
                    "2017–2021 frozen vs. retrain-on-alert metrics, alerts, and "
                    "`reports/replay/replay_pr_auc_lift.png`."
                ),
                "",
            ]
        )
        return lines

    rows = _read_csv_rows(replay_metrics_path)
    if not rows:
        lines.extend(["> Replay metrics CSV is empty.", ""])
        return lines

    policy_col = _pick_col(rows[0], ("policy", "policy_name", "strategy"))
    pr_col = _pick_col(rows[0], ("pr_auc", "mean_pr_auc"))
    lift_col = _pick_col(rows[0], ("lift_at_10", "top10_lift", "lift_top10"))
    brier_col = _pick_col(rows[0], ("brier_score", "brier"))

    grouped: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        key = r[policy_col] if policy_col else "default"
        grouped.setdefault(key, []).append(r)

    lines.extend(
        [
            "| Policy | Months | Mean PR-AUC | Mean Lift@10% | Mean Brier |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for policy, p_rows in grouped.items():
        n_months = len(p_rows)
        mean_pr = (
            sum(float(r[pr_col]) for r in p_rows if r.get(pr_col, "") != "") / n_months
            if pr_col
            else None
        )
        mean_lift = (
            sum(float(r[lift_col]) for r in p_rows if r.get(lift_col, "") != "") / n_months
            if lift_col
            else None
        )
        mean_brier = (
            sum(float(r[brier_col]) for r in p_rows if r.get(brier_col, "") != "") / n_months
            if brier_col
            else None
        )
        lines.append(
            f"| {policy} | {n_months} | {_fmt_float(mean_pr)} | "
            f"{_fmt_float(mean_lift, 2)}x | {_fmt_float(mean_brier)} |"
        )
    lines.append("")

    if replay_alerts_path.exists():
        alert_rows = _read_csv_rows(replay_alerts_path)
        lines.append(f"- **Total replay alert events logged:** `{len(alert_rows)}`")

    if replay_chart_path.exists():
        lines.append(f"- **Chart:** ![Replay PR-AUC and Lift]({replay_chart_path.as_posix()})")
    else:
        lines.append(f"- **Chart path:** `{replay_chart_path.as_posix()}`")

    if replay_summary_path.exists():
        summary_text = replay_summary_path.read_text(encoding="utf-8").strip()
        if summary_text:
            lines.extend(["", summary_text])

    lines.append("")
    return lines


def build_results_markdown(root: Path = Path(".")) -> str:
    """Build the full markdown block from generated report and champion metadata files."""
    test_metrics_path = root / "reports" / "metrics" / "test_metrics.json"
    slices_path = root / "reports" / "metrics" / "slices.csv"
    fi_path = root / "reports" / "metrics" / "feature_importance.csv"
    metadata_path = root / "artifacts" / "champion" / "metadata.json"

    for required in (test_metrics_path, slices_path, fi_path, metadata_path):
        if not required.exists():
            raise FileNotFoundError(f"Required generated file not found: {required}")

    test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    slices_rows = _read_csv_rows(slices_path)
    fi_rows = _read_csv_rows(fi_path)

    replay_dir = root / "reports" / "replay"
    sections: list[str] = ["## Results", ""]
    sections.extend(_render_model_table(test_metrics, metadata))
    sections.extend(_render_replay_eval_section(test_metrics))
    sections.extend(_render_slice_summary(slices_rows))
    sections.extend(_render_feature_importance(fi_rows))
    sections.extend(
        _render_drift_replay_section(
            replay_dir / "replay_metrics.csv",
            replay_dir / "replay_alerts.csv",
            replay_dir / "replay_summary.md",
            Path("reports/replay/replay_pr_auc_lift.png"),
        )
    )
    return "\n".join(sections).rstrip()


def update_readme(readme_path: Path, rendered_block: str, *, check: bool = False) -> bool:
    """Replace the RESULTS marker block in README.md; return True if updated/matched."""
    content = readme_path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"Could not find valid {START_MARKER} ... {END_MARKER} markers in {readme_path}"
        )

    before = content[: start_idx + len(START_MARKER)]
    after = content[end_idx:]
    new_content = f"{before}\n{rendered_block}\n{after}"

    if check:
        return content == new_content

    readme_path.write_text(new_content, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for rendering generated results into README.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Repository root directory (default: current directory).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Path to README.md (default: <root>/README.md).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if README.md is out of date instead of modifying it.",
    )
    args = parser.parse_args(argv)

    readme_path = args.readme or (args.root / "README.md")
    rendered = build_results_markdown(args.root)
    ok = update_readme(readme_path, rendered, check=args.check)
    if args.check and not ok:
        print(f"{readme_path} is out of date; run scripts/render_results.py.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
