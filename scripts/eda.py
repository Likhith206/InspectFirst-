"""Exploratory Data Analysis report generator for Chicago Food Inspections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from inspectfirst.config import Settings, load_config
from inspectfirst.logs import get_logger

logger = get_logger(__name__)


def _count_violations(text: Any) -> int:
    """Count ` | `-separated violation entries in an inspection's violations string."""
    if text is None or pd.isna(text):
        return 0
    s = str(text).strip()
    if not s:
        return 0
    return len([part for part in s.split(" | ") if part.strip()])


def generate_eda_report(cfg: Settings) -> Path:
    """Generate EDA markdown report and charts under reports/eda/."""
    processed_path = cfg.paths.data_dir / "processed" / "inspections.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed inspections file not found at {processed_path}. Run ingest first."
        )

    eda_dir = cfg.paths.reports_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_path)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    df["year_month"] = df["inspection_date"].dt.to_period("M").dt.to_timestamp()
    df["year"] = df["inspection_date"].dt.year

    ingest_manifest_path = cfg.paths.reports_dir / "validation" / "latest_ingest.json"
    ingest_manifest: dict[str, Any] = {}
    if ingest_manifest_path.exists():
        ingest_manifest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))

    probe_path = cfg.paths.reports_dir / "validation" / "system_fields_probe.json"
    probe: dict[str, Any] = {}
    if probe_path.exists():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))

    # 1. Monthly volume by top inspection types
    top_types = df["inspection_type_norm"].value_counts().head(6).index.tolist()
    vol_df = df.copy()
    vol_df["type_group"] = vol_df["inspection_type_norm"].where(
        vol_df["inspection_type_norm"].isin(top_types), "other"
    )
    monthly_vol = vol_df.groupby(["year_month", "type_group"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 5))
    monthly_vol.plot(ax=ax, linewidth=1.2)
    ax.axvline(pd.Timestamp("2018-07-01"), color="black", linestyle="--", label="2018-07 Food Code")
    ax.axvline(pd.Timestamp("2020-03-01"), color="red", linestyle=":", label="2020-03 COVID-19")
    ax.set_title("Monthly Inspection Volume by Normalized Type")
    ax.set_xlabel("Month")
    ax.set_ylabel("Inspections")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    vol_png = eda_dir / "monthly_volume_by_type.png"
    fig.savefig(vol_png, dpi=150)
    plt.close(fig)

    # 2. Monthly routine fail rate
    routine_outcome = df.loc[
        (df["inspection_type_norm"] == cfg.labels.routine_type)
        & (df["results"].isin([*cfg.labels.positive, *cfg.labels.negative]))
    ].copy()
    routine_outcome["is_fail"] = routine_outcome["results"].isin(cfg.labels.positive).astype(int)
    monthly_fail = routine_outcome.groupby("year_month").agg(
        n=("is_fail", "count"),
        fail_rate=("is_fail", "mean"),
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly_fail.index, monthly_fail["fail_rate"], color="#1f77b4", linewidth=1.5)
    ax.axvline(pd.Timestamp("2018-07-01"), color="black", linestyle="--", label="2018-07-01")
    ax.axvline(pd.Timestamp("2020-03-01"), color="red", linestyle=":", label="2020-03-01")
    ax.set_title("Monthly Routine (Canvass) Fail Rate")
    ax.set_xlabel("Month")
    ax.set_ylabel("Fail Rate")
    ax.set_ylim(0, min(1.0, float(monthly_fail["fail_rate"].max()) * 1.25))
    ax.legend()
    fig.tight_layout()
    fail_png = eda_dir / "monthly_routine_fail_rate.png"
    fig.savefig(fail_png, dpi=150)
    plt.close(fig)

    # 3. Results share by year
    results_year = df.groupby(["year", "results"]).size().unstack(fill_value=0)
    results_share = results_year.div(results_year.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(12, 5))
    results_share.plot(kind="bar", stacked=True, ax=ax, width=0.85)
    ax.set_title("Inspection Results Share by Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of Inspections")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.tight_layout()
    results_png = eda_dir / "results_share_by_year.png"
    fig.savefig(results_png, dpi=150)
    plt.close(fig)

    # 4. Violations per inspection before vs after 2018-07-01
    df["violation_count"] = df["violations"].map(_count_violations)
    cutoff = pd.Timestamp("2018-07-01")
    df["code_era"] = (
        df["inspection_date"].lt(cutoff).map({True: "Pre-2018-07", False: "Post-2018-07"})
    )
    viol_stats = df.groupby("code_era")["violation_count"].agg(["count", "mean", "median", "max"])

    fig, ax = plt.subplots(figsize=(8, 4))
    pre_vals = df.loc[df["code_era"] == "Pre-2018-07", "violation_count"].clip(upper=20)
    post_vals = df.loc[df["code_era"] == "Post-2018-07", "violation_count"].clip(upper=20)
    ax.hist(
        [pre_vals, post_vals],
        bins=range(0, 22),
        density=True,
        label=["Pre-2018-07", "Post-2018-07"],
        alpha=0.75,
    )
    ax.set_title("Violations per Inspection (Clipped at 20): Pre vs Post 2018-07-01")
    ax.set_xlabel("Number of Violation Items")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    viol_png = eda_dir / "violations_before_after_2018.png"
    fig.savefig(viol_png, dpi=150)
    plt.close(fig)

    # 5. Top facility types
    top_fac = df["facility_type_norm"].fillna("<missing>").value_counts().head(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    top_fac.sort_values().plot(kind="barh", ax=ax, color="#2ca02c")
    ax.set_title("Top 15 Normalized Facility Types")
    ax.set_xlabel("Inspections")
    fig.tight_layout()
    fac_png = eda_dir / "top_facility_types.png"
    fig.savefig(fac_png, dpi=150)
    plt.close(fig)

    # 6. Normalized inspection-type table
    type_table = (
        df.groupby(["inspection_type_norm", "inspection_type"], dropna=False)
        .size()
        .reset_index(name="rows")
        .sort_values("rows", ascending=False)
        .head(30)
    )

    # Pre vs post 2018 and 2020 fail rates
    pre_2018_fail = float(
        routine_outcome.loc[routine_outcome["inspection_date"] < "2018-07-01", "is_fail"].mean()
    )
    post_2018_fail = float(
        routine_outcome.loc[routine_outcome["inspection_date"] >= "2018-07-01", "is_fail"].mean()
    )
    y2019_fail = float(routine_outcome.loc[routine_outcome["year"] == 2019, "is_fail"].mean())
    y2020_fail = float(routine_outcome.loc[routine_outcome["year"] == 2020, "is_fail"].mean())
    y2021_fail = float(routine_outcome.loc[routine_outcome["year"] == 2021, "is_fail"].mean())

    n_total = len(df)
    n_missing_lic = int(df["is_missing_or_zero_license"].sum())
    n_dup_ldt = int(df["is_dup_license_date_type"].sum())
    n_outside_bbox = int(df["is_outside_bbox"].sum())

    n_unique_lic = df.loc[~df["is_missing_or_zero_license"], "license_"].nunique()
    min_dt = df["inspection_date"].min().date()
    max_dt = df["inspection_date"].max().date()
    dups_removed = ingest_manifest.get("duplicates_removed", "N/A")
    quarantined_rows = ingest_manifest.get("quarantined_rows", "N/A")
    distinct_created = probe.get("distinct_created_at", "N/A")

    md_lines = [
        "# InspectFirst Exploratory Data Analysis",
        "",
        "## Dataset Summary",
        f"- Processed rows: **{n_total:,}**",
        f"- Date range: **{min_dt}** to **{max_dt}**",
        f"- Unique licenses (> 0): **{n_unique_lic:,}**",
        f"- API `count(*)` at ingest: **{ingest_manifest.get('api_count', 'N/A')}**",
        f"- Raw rows pulled: **{ingest_manifest.get('raw_rows', 'N/A')}**",
        f"- `inspection_id` duplicates removed: **{dups_removed}**",
        f"- Quarantined rows: **{quarantined_rows}**",
        "",
        "## License & Duplicate Quirks",
        (
            f"- Missing or `license_ <= 0` rows: **{n_missing_lic:,}** "
            f"({n_missing_lic / n_total:.2%})"
        ),
        (
            f"- Same `(license_, inspection_date, inspection_type_norm)` rows flagged: "
            f"**{n_dup_ldt:,}** ({n_dup_ldt / n_total:.2%})"
        ),
        (
            f"- Rows outside Chicago bounding box: **{n_outside_bbox:,}** "
            f"({n_outside_bbox / n_total:.4%})"
        ),
        "",
        "## System Fields Probe (`:created_at` / `:updated_at`)",
        f"- `has_created_at`: `{probe.get('has_created_at', 'N/A')}`",
        (
            f"- `created_at_varies`: `{probe.get('created_at_varies', 'N/A')}` "
            f"(distinct sampled values: `{distinct_created}`)"
        ),
        f"- Sample `:created_at`: `{probe.get('sample_created_at', [])}`",
        "",
        "## Regime Shifts: July 2018 Food Code & 2020 COVID-19",
        f"- Routine (`canvass`) fail rate pre-2018-07-01: **{pre_2018_fail:.2%}**",
        f"- Routine (`canvass`) fail rate post-2018-07-01: **{post_2018_fail:.2%}**",
        (
            f"- Routine (`canvass`) fail rate in 2019 / 2020 / 2021: "
            f"**{y2019_fail:.2%}** / **{y2020_fail:.2%}** / **{y2021_fail:.2%}**"
        ),
        "",
        "### Violations Count Pre vs Post 2018-07-01",
        "| Era | Rows | Mean Violations | Median | Max |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for era, row in viol_stats.iterrows():
        cnt = int(row["count"])
        mx = int(row["max"])
        md_lines.append(f"| {era} | {cnt:,} | {row['mean']:.2f} | {row['median']:.1f} | {mx} |")

    md_lines.extend(
        [
            "",
            "## Top Normalized Inspection Types (Top 30 Raw-to-Normalized Variants)",
            "| Normalized Type | Raw Value | Rows |",
            "| --- | --- | ---: |",
        ]
    )
    for _, row in type_table.iterrows():
        md_lines.append(
            f"| `{row['inspection_type_norm']}` | {row['inspection_type']} | {int(row['rows']):,} |"
        )

    md_lines.extend(
        [
            "",
            "## Top 15 Normalized Facility Types",
            "| Normalized Facility Type | Rows |",
            "| --- | ---: |",
        ]
    )
    for fac, cnt in top_fac.items():
        md_lines.append(f"| `{fac}` | {int(cnt):,} |")

    md_lines.extend(
        [
            "",
            "## Charts",
            "![Monthly Volume](monthly_volume_by_type.png)",
            "![Monthly Routine Fail Rate](monthly_routine_fail_rate.png)",
            "![Results Share by Year](results_share_by_year.png)",
            "![Violations Before/After 2018](violations_before_after_2018.png)",
            "![Top Facility Types](top_facility_types.png)",
        ]
    )

    eda_md = eda_dir / "eda.md"
    eda_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Wrote EDA report to %s", eda_md)
    return eda_md


def main() -> None:
    cfg = load_config()
    generate_eda_report(cfg)


if __name__ == "__main__":
    main()
