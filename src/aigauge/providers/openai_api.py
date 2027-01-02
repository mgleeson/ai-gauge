from __future__ import annotations

from calendar import monthrange
from datetime import datetime, timedelta, timezone
from decimal import Decimal, DecimalException
from typing import Callable, Literal

import requests

from ..config import get_account_api_key
from ..models import SnapshotStatus, UsageMetric, UsageSnapshot
from .base import Provider

OPENAI_COSTS_URL = "https://api.openai.com/v1/organization/costs"
OPENAI_SPEND_LIMIT_URL = "https://api.openai.com/v1/organization/spend_limit"
_MAX_PAGES = 4
_REPORTING_NOTE = "OpenAI reports spend in UTC. Recent costs can take time to appear."
_LIMIT_UNAVAILABLE = "Organization limit unavailable"
_LIMIT_READ_HINT = "Set Organization Administration to Read on the Admin API key."


class _CostsHTTPError(Exception):
    def __init__(self, status: int):
        self.status = status


class _SpendLimitAccessDenied(Exception):
    pass


def _headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Accept": "application/json"}


def _utc_month_bounds(now: datetime) -> tuple[datetime, datetime]:
    start = now.astimezone(timezone.utc).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    return start, start + timedelta(days=monthrange(start.year, start.month)[1])


def _read_costs(key: str, now: datetime) -> tuple[Decimal, Decimal]:
    now = now.astimezone(timezone.utc)
    today_start = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    month_start = int(_utc_month_bounds(now)[0].timestamp())
    end = int(now.timestamp())
    params: dict[str, str | int] = {
        "start_time": month_start,
        "bucket_width": "1d",
        "limit": 31,
    }
    if end > month_start:
        params["end_time"] = end
    headers = _headers(key)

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


def _read_spend_limit(key: str) -> int | None:
    """Return a configured limit in cents. Raise if its status is unknown."""
    response = requests.get(
        OPENAI_SPEND_LIMIT_URL, headers=_headers(key), timeout=10,
        allow_redirects=False,
    )
    if response.status_code == 403:
        raise _SpendLimitAccessDenied
    if response.status_code == 404:
        payload = response.json()
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        if isinstance(message, str) and (
            message.strip().rstrip(".").casefold()
            == "no organization spend limit is configured"
        ):
            return None
    if response.status_code != 200:
        raise ValueError("Could not read the organization limit")

    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Unexpected organization limit response")
    cents = payload.get("threshold_amount")
    if (
        payload.get("object") != "organization.spend_limit"
        or payload.get("currency") != "USD"
        or payload.get("interval") != "month"
        or type(cents) is not int
        or not 0 < cents <= 2**63 - 1
    ):
        raise ValueError("Unexpected organization limit response")
    return cents


def _format_usd(value: Decimal) -> str:
    rounded = value.quantize(Decimal("0.01"))
    return f"-${abs(rounded):,.2f}" if rounded < 0 else f"${abs(rounded):,.2f}"


def _spend_metrics(
    today: Decimal,
    month: Decimal,
    organization_limit: int | None,
    manual_budget: int,
    *,
    now: datetime,
    limit_issue: Literal["denied", "unavailable"] | None,
) -> list[UsageMetric]:
    note = _REPORTING_NOTE
    if limit_issue == "denied":
        note += f"\nOpenAI denied access to the organization limit (HTTP 403). {_LIMIT_READ_HINT}"
    elif limit_issue == "unavailable":
        note += f"\n{_LIMIT_UNAVAILABLE}."
    scale_cents = organization_limit or manual_budget
    source = ""
    month_ui = _format_usd(month)
    if organization_limit:
        source = "Org limit"
        note += "\nOrg limit is the hard spend limit configured in OpenAI."
    elif manual_budget:
        source = "Manual budget"
        note += "\nManual budget is a display reference."

    metrics = [UsageMetric(
        label=f"{source} · Today {_format_usd(today)} · Month {month_ui}",
        note=note,
        guard_eligible=False,
    )]
    if scale_cents:
        scale = Decimal(scale_cents) / 100
        start, reset = _utc_month_bounds(now)
        metrics.append(UsageMetric(
            label=f"Month ({month_ui}/{_format_usd(scale)})",
            percent_used=float(max(Decimal(0), month / scale * 100)),
            resets_at=reset,
            window=reset - start,
            note=note,
            guard_eligible=False,
            track_history=False,
        ))
    if limit_issue == "denied":
        metrics.append(UsageMetric(
            label="Limit access denied · Organization Administration → Read",
            note=note,
            guard_eligible=False,
        ))
    elif limit_issue == "unavailable" and scale_cents:
        metrics.append(UsageMetric(label=_LIMIT_UNAVAILABLE, guard_eligible=False))
    return metrics


class OpenAIApiProvider(Provider):
    name = "openai_api"
    display_name = "OpenAI API"

    def __init__(self, account_id: str = "openai_api", monthly_budget_cents: int = 0):
        self._account_id = account_id
        self._monthly_budget_cents = monthly_budget_cents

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
            now = datetime.now(timezone.utc)
            try:
                today, month = _read_costs(key, now)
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

            organization_limit = None
            limit_issue = None
            try:
                organization_limit = _read_spend_limit(key)
            except _SpendLimitAccessDenied:
                limit_issue = "denied"
            except (ValueError, requests.RequestException):
                limit_issue = "unavailable"
            try:
                metrics = _spend_metrics(
                    today, month, organization_limit, self._monthly_budget_cents,
                    now=now, limit_issue=limit_issue,
                )
            except DecimalException:
                return self._failure(
                    SnapshotStatus.ERROR, "OpenAI returned an invalid cost or limit amount."
                )
            return UsageSnapshot(
                provider=self._account_id,
                status=SnapshotStatus.OK,
                metrics=metrics,
            )

        self._run_async(work, on_done)
