"""Socrata SODA 2.1 client for City of Chicago Food Inspections (4ijn-s7e5)."""

from __future__ import annotations

import os
import random
import time
from typing import Any

import pandas as pd
import requests

from inspectfirst.config import SocrataConfig
from inspectfirst.logs import get_logger

logger = get_logger(__name__)

EXPECTED_FIELDS: tuple[str, ...] = (
    "inspection_id",
    "dba_name",
    "aka_name",
    "license_",
    "facility_type",
    "risk",
    "address",
    "city",
    "state",
    "zip",
    "inspection_date",
    "inspection_type",
    "results",
    "violations",
    "latitude",
    "longitude",
    "location",
)

COMMUNITY_AREA_FIELD = ":@computed_region_vrxf_vc4k"
USER_AGENT = "InspectFirst/0.1.0 (Chicago Food Inspection Risk Ranking)"


class SchemaMismatchError(RuntimeError):
    """Raised when the upstream Socrata dataset schema misses expected columns."""


class SocrataClient:
    """HTTP client for SODA 2.1 queries against data.cityofchicago.org."""

    def __init__(
        self,
        cfg: SocrataConfig,
        app_token: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_url = f"https://{cfg.domain}"
        self._token = (
            app_token if app_token is not None else os.environ.get("SOCRATA_APP_TOKEN", "").strip()
        )
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        if self._token:
            self.session.headers.update({"X-App-Token": self._token})

    def _request_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """Issue a GET request with exponential backoff and jitter on 429/5xx."""
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.cfg.timeout_s)
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    raise requests.HTTPError(
                        f"Retryable HTTP {resp.status_code} from {url}", response=resp
                    )
                resp.raise_for_status()
                return resp.json()
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if (
                    isinstance(exc, requests.HTTPError)
                    and status is not None
                    and status != 429
                    and not (500 <= status < 600)
                ):
                    raise
                last_exc = exc
                if attempt >= self.cfg.max_retries:
                    break
                base_delay = min(60.0, 2.0**attempt)
                jitter = random.uniform(0.0, 0.5 * base_delay)
                delay = base_delay + jitter
                logger.warning(
                    "Socrata request failed (attempt %d/%d, status=%s); retrying in %.2fs",
                    attempt + 1,
                    self.cfg.max_retries,
                    status,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Socrata request failed after {self.cfg.max_retries + 1} attempts: {url}"
        ) from last_exc

    def fetch_columns(self) -> list[dict[str, Any]]:
        """Fetch dataset column metadata from Socrata columns.json."""
        data = self._request_json(f"/api/views/{self.cfg.dataset_id}/columns.json")
        if not isinstance(data, list):
            raise RuntimeError("Unexpected columns.json response format.")
        return data

    def assert_schema(self) -> tuple[list[str], bool]:
        """Verify expected columns exist in columns.json and detect community_area."""
        columns = self.fetch_columns()
        field_names = [str(c.get("fieldName", "")) for c in columns if c.get("fieldName")]
        field_set = set(field_names)

        missing = [f for f in EXPECTED_FIELDS if f not in field_set]
        if missing:
            raise SchemaMismatchError(
                f"Socrata schema mismatch for {self.cfg.dataset_id}: missing {missing}"
            )

        has_community_area = COMMUNITY_AREA_FIELD in field_set
        if not has_community_area:
            logger.warning(
                "Computed region field %s not present; slices will fall back to zip.",
                COMMUNITY_AREA_FIELD,
            )
        return field_names, has_community_area

    def fetch_metadata(self) -> dict[str, Any]:
        """Fetch view metadata including rowsUpdatedAt."""
        data = self._request_json(f"/api/views/{self.cfg.dataset_id}")
        if not isinstance(data, dict):
            raise RuntimeError("Unexpected view metadata format.")
        return data

    def fetch_count(self, where: str | None = None) -> int:
        """Fetch row count from SODA 2.1 resource endpoint."""
        params: dict[str, Any] = {"$select": "count(*)"}
        if where:
            params["$where"] = where
        data = self._request_json(f"/resource/{self.cfg.dataset_id}.json", params=params)
        if not data or not isinstance(data, list):
            raise RuntimeError(f"Unexpected count response: {data}")
        row = data[0]
        count_val = row.get("count") or next(iter(row.values()))
        return int(count_val)

    def probe_system_fields(self, sample_limit: int = 20) -> dict[str, Any]:
        """Probe `:created_at` and `:updated_at` to check whether `:created_at` varies."""
        early = self._request_json(
            f"/resource/{self.cfg.dataset_id}.json",
            params={"$select": ":*,*", "$limit": sample_limit, "$order": "inspection_id ASC"},
        )
        late = self._request_json(
            f"/resource/{self.cfg.dataset_id}.json",
            params={"$select": ":*,*", "$limit": sample_limit, "$order": "inspection_id DESC"},
        )
        combined = (early or []) + (late or [])
        created_vals = [r.get(":created_at") for r in combined if r.get(":created_at") is not None]
        updated_vals = [r.get(":updated_at") for r in combined if r.get(":updated_at") is not None]
        distinct_created = len(set(created_vals))
        return {
            "sample_rows": len(combined),
            "has_created_at": len(created_vals) > 0,
            "has_updated_at": len(updated_vals) > 0,
            "distinct_created_at": distinct_created,
            "created_at_varies": distinct_created > 1,
            "sample_created_at": created_vals[:5],
            "sample_updated_at": updated_vals[:5],
        }

    def fetch_rows(
        self,
        where: str | None = None,
        include_community_area: bool = True,
        include_system_created_at: bool = False,
    ) -> pd.DataFrame:
        """Page through all matching rows ordered deterministically by inspection_id."""
        select_cols = list(EXPECTED_FIELDS)
        if include_community_area:
            select_cols.append(COMMUNITY_AREA_FIELD)
        if include_system_created_at:
            select_cols.append(":created_at")

        select_expr = ",".join(select_cols)
        all_rows: list[dict[str, Any]] = []
        offset = 0

        while True:
            params: dict[str, Any] = {
                "$select": select_expr,
                "$limit": self.cfg.page_size,
                "$offset": offset,
                "$order": "inspection_id",
            }
            if where:
                params["$where"] = where

            page = self._request_json(f"/resource/{self.cfg.dataset_id}.json", params=params)
            if not isinstance(page, list):
                raise RuntimeError("Unexpected SODA page payload (expected list).")
            if not page:
                break

            all_rows.extend(page)
            logger.info("Fetched %d rows (offset=%d, total=%d)", len(page), offset, len(all_rows))
            if len(page) < self.cfg.page_size:
                break
            offset += self.cfg.page_size

        if not all_rows:
            cols = list(EXPECTED_FIELDS)
            if include_community_area:
                cols.append("community_area")
            if include_system_created_at:
                cols.append("socrata_created_at")
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(all_rows)
        if COMMUNITY_AREA_FIELD in df.columns:
            df = df.rename(columns={COMMUNITY_AREA_FIELD: "community_area"})
        elif include_community_area:
            df["community_area"] = pd.NA

        if ":created_at" in df.columns:
            df = df.rename(columns={":created_at": "socrata_created_at"})

        return df
