"""Capture a stratified, deterministic fixture from processed inspections."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inspectfirst.config import load_config
from inspectfirst.logs import get_logger

logger = get_logger(__name__)


def build_sample_fixture(
    processed_path: Path,
    output_path: Path,
    target_licenses: int = 150,
    max_rows: int = 3000,
    seed: int = 42,
) -> pd.DataFrame:
    """Select ~150 licenses stratified by risk with full histories, capped at 3,000 rows."""
    df = pd.read_parquet(processed_path)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])

    valid_lic = df.loc[(~df["is_missing_or_zero_license"]) & df["license_"].notna()].copy()
    max_date = valid_lic["inspection_date"].max()
    recent_cutoff = max_date - pd.DateOffset(months=9)

    # Prefer licenses active recently with routine inspections so CI smoke splits have labels
    lic_stats = (
        valid_lic.sort_values("inspection_date")
        .groupby("license_", as_index=False)
        .agg(
            n_rows=("inspection_id", "count"),
            n_recent_routine=(
                "inspection_type_norm",
                lambda s: int((s == "canvass").sum()),
            ),
            latest_date=("inspection_date", "max"),
            risk=("risk", "last"),
        )
    )
    eligible = lic_stats.loc[
        (lic_stats["latest_date"] >= recent_cutoff)
        & (lic_stats["n_recent_routine"] >= 2)
        & (lic_stats["n_rows"] <= 30)
    ].copy()

    if len(eligible) < target_licenses:
        eligible = lic_stats.loc[lic_stats["n_rows"] <= 40].copy()

    rng = np.random.default_rng(seed)
    eligible["risk_stratum"] = eligible["risk"].fillna("Missing")
    strata = eligible["risk_stratum"].value_counts(normalize=True)

    chosen_licenses: list[int] = []
    for stratum, prop in strata.items():
        pool = eligible.loc[eligible["risk_stratum"] == stratum, "license_"].tolist()
        take = max(1, min(len(pool), int(round(prop * target_licenses))))
        sampled = rng.choice(pool, size=take, replace=False).tolist()
        chosen_licenses.extend(int(x) for x in sampled)

    # Trim or top up to target_licenses
    chosen_set = list(dict.fromkeys(chosen_licenses))
    if len(chosen_set) > target_licenses:
        chosen_set = list(rng.choice(chosen_set, size=target_licenses, replace=False))
    elif len(chosen_set) < target_licenses:
        remaining = [int(x) for x in eligible["license_"].tolist() if int(x) not in chosen_set]
        need = min(len(remaining), target_licenses - len(chosen_set))
        if need > 0:
            chosen_set.extend(int(x) for x in rng.choice(remaining, size=need, replace=False))

    sample = valid_lic.loc[valid_lic["license_"].isin(chosen_set)].copy()

    # Enforce max_rows cap by dropping licenses with the most rows if needed
    if len(sample) > max_rows:
        counts = sample.groupby("license_")["inspection_id"].count().sort_values(ascending=False)
        for lic in counts.index:
            if len(sample) <= max_rows:
                break
            sample = sample.loc[sample["license_"] != lic]

    sample = sample.sort_values(["inspection_date", "inspection_id"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(output_path, index=False)
    logger.info(
        "Captured fixture: %d rows across %d licenses -> %s",
        len(sample),
        sample["license_"].nunique(),
        output_path,
    )
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture stratified test fixture.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=Path("tests/fixtures/inspections_sample.parquet")
    )
    parser.add_argument("--licenses", type=int, default=150)
    parser.add_argument("--max-rows", type=int, default=3000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_path = cfg.paths.data_dir / "processed" / "inspections.parquet"
    build_sample_fixture(
        processed_path=processed_path,
        output_path=args.output,
        target_licenses=args.licenses,
        max_rows=args.max_rows,
        seed=cfg.project.seed,
    )


if __name__ == "__main__":
    main()
