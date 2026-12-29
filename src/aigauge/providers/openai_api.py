from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, DecimalException
from typing import Callable

import requests

from ..config import get_account_api_key
from ..models import SnapshotStatus, UsageMetric, UsageSnapshot
from .base import Provider

OPENAI_COSTS_URL = "https://api.openai.com/v1/organization/costs"
_MAX_PAGES = 4
_REPORTING_NOTE = "OpenAI reports spend in UTC. Recent costs can take time to appear."


class _CostsHTTPError(Exception):
    def __init__(self, status: int):
        self.status = status


def _read_costs(key: str, now: datetime) -> tuple[Decimal, Decimal]:
    today_start = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    month_start = int(
        now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    )
    end = int(now.timestamp())
    params: dict[str, str | int] = {
        "start_time": month_start,
        "bucket_width": "1d",
        "limit": 31,
    }
    if end > month_start:
        params["end_time"] = end
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}

    today = month = Decimal(0)
    seen_buckets: set[int] = set()
    seen_cursors: set[str] = set()
    for _ in range(_MAX_PAGES):
        response = requests.get(
            OPENAI_COSTS_URL, params=params, headers=headers, timeout=10,
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise _CostsHTTPError(response.status_code)
        payload = response.json(parse_float=Decimal)
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("data"), list)
            or type(payload.get("has_more")) is not bool
        ):
            raise ValueError("Unexpected costs page")
        for bucket in payload["data"]:
            if not isinstance(bucket, dict):
                raise ValueError("Unexpected costs bucket")
            start = bucket.get("start_time")
            results = bucket.get("results")
            if (
                type(start) is not int
                or not month_start <= start <= today_start
                or (start - month_start) % 86400
                or start in seen_buckets
                or not isinstance(results, list)
            ):
                raise ValueError("Unexpected costs bucket")
            seen_buckets.add(start)
            for row in results:
                amount = row.get("amount") if isinstance(row, dict) else None
                if not isinstance(amount, dict) or amount.get("currency") != "usd":
                    raise ValueError("Expected a USD cost")
                value = amount.get("value")
                if type(value) not in (Decimal, int) or not Decimal(value).is_finite():
                    raise ValueError("Invalid cost amount")
                month += value
                if start == today_start:
                    today += value
        if not payload["has_more"]:
            return today, month
        cursor = payload.get("next_page")
        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
            raise ValueError("Invalid costs cursor")
        seen_cursors.add(cursor)
        params["page"] = cursor
    raise ValueError("Incomplete costs report")


def _format_usd(value: Decimal) -> str:
    rounded = value.quantize(Decimal("0.01"))
    return f"-${abs(rounded):,.2f}" if rounded < 0 else f"${abs(rounded):,.2f}"


class OpenAIApiProvider(Provider):
    name = "openai_api"
    display_name = "OpenAI API"

    def __init__(self, account_id: str = "openai_api"):
        self._account_id = account_id

    def _failure(self, status: SnapshotStatus, message: str) -> UsageSnapshot:
        return UsageSnapshot(provider=self._account_id, status=status, error=message)

    def refresh(self, on_done: Callable[[UsageSnapshot], None]) -> None:
        key = get_account_api_key(self.name, self._account_id)
        if not key:
            on_done(self._failure(
                SnapshotStatus.AUTH_REQUIRED,
                "Add an OpenAI organization Admin API key in Settings.",
            ))
            return

        def work() -> UsageSnapshot:
            try:
                today, month = _read_costs(key, datetime.now(timezone.utc))
                labels = (
                    f"Today {_format_usd(today)}",
                    f"Month to date {_format_usd(month)}",
                )
            except _CostsHTTPError as exc:
                if exc.status in (401, 403):
                    return self._failure(
                        SnapshotStatus.AUTH_REQUIRED,
                        "OpenAI denied access to costs. Check the organization "
                        "Admin API key and its Usage API read access in Settings.",
                    )
                if exc.status == 429:
                    return self._failure(
                        SnapshotStatus.ERROR, "OpenAI Costs API rate limited the refresh."
                    )
                return self._failure(
                    SnapshotStatus.ERROR, f"OpenAI Costs API returned HTTP {exc.status}."
                )
            except requests.Timeout:
                return self._failure(SnapshotStatus.ERROR, "OpenAI Costs API timeout.")
            except (ValueError, DecimalException):
                return self._failure(
                    SnapshotStatus.ERROR, "OpenAI returned an incomplete or invalid costs report."
                )
            except requests.RequestException:
                return self._failure(SnapshotStatus.ERROR, "Could not reach the OpenAI Costs API.")
            return UsageSnapshot(
                provider=self._account_id,
                status=SnapshotStatus.OK,
                metrics=[
                    UsageMetric(label=label, note=_REPORTING_NOTE, guard_eligible=False)
                    for label in labels
                ],
            )

        self._run_async(work, on_done)
