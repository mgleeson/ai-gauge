import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import requests

from aigauge.config import Config
from aigauge.models import SnapshotStatus
from aigauge.providers import openai_api
from aigauge.widget import UsageWidget


NOW = datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
MONTH = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())
TODAY = int(datetime(2026, 12, 15, tzinfo=timezone.utc).timestamp())


def _bucket(start, *values):
    return {
        "start_time": start,
        "results": [{"amount": {"value": value, "currency": "usd"}} for value in values],
    }


def _response(data=None, *, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(data).encode()
    return response


def test_costs_sum_daily_buckets_across_pages(monkeypatch):
    pages = iter([
        _response({
            "data": [_bucket(MONTH, 2.29)],
            "has_more": True,
            "next_page": "next",
        }),
        _response({
            "data": [_bucket(TODAY, 0.004, 0.004, 1.99, -0.1)],
            "has_more": False,
        }),
    ])
    calls = []

    def get(url, **kwargs):
        assert url == openai_api.OPENAI_COSTS_URL
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"
        assert kwargs["allow_redirects"] is False
        calls.append(kwargs["params"].copy())
        return next(pages)

    monkeypatch.setattr(openai_api.requests, "get", get)
    assert openai_api._read_costs("test-key", NOW) == (
        Decimal("1.898"), Decimal("4.188"),
    )
    assert calls[0] == {
        "start_time": MONTH, "end_time": int(NOW.timestamp()),
        "limit": 31, "bucket_width": "1d",
    }
    assert calls[1] == {**calls[0], "page": "next"}


@pytest.fixture
def refresh(monkeypatch):
    provider = openai_api.OpenAIApiProvider("openai_api-work")

    def run(*, key="test-key", response=None):
        def get_key(kind, account_id):
            assert (kind, account_id) == ("openai_api", "openai_api-work")
            return key

        def get(*_, **__):
            assert key
            return response

        monkeypatch.setattr(openai_api, "get_account_api_key", get_key)
        monkeypatch.setattr(openai_api.requests, "get", get)
        monkeypatch.setattr(provider, "_run_async", lambda work, done: done(work()))
        results = []
        provider.refresh(results.append)
        snapshot, = results
        assert snapshot.provider == "openai_api-work"
        assert snapshot.raw == {}
        return snapshot

    return run


def test_openai_spend_widget_shows_valid_zero_as_dollars(qtbot, refresh):
    snapshot = refresh(response=_response({"data": [], "has_more": False}))
    assert snapshot.status == SnapshotStatus.OK
    assert not any(metric.guard_eligible for metric in snapshot.metrics)

    widget = UsageWidget(Config())
    qtbot.addWidget(widget)
    widget.update_snapshot(snapshot, "OpenAI API (Work)")
    tile = widget._tiles[snapshot.provider]
    assert [row.label.text() for row in tile._rows] == [
        "Today $0.00", "Month to date $0.00",
    ]
    assert all(row.bar.isHidden() for row in tile._rows)
    chip = widget._summary_chip(snapshot.provider)
    qtbot.addWidget(chip)
    assert "Month to date $0.00" in chip.toolTip()


@pytest.mark.parametrize("status", [401, 403])
def test_openai_denied_costs_reports_setup(refresh, status):
    snapshot = refresh(response=_response({"secret": "do not expose"}, status=status))
    assert snapshot.status == SnapshotStatus.AUTH_REQUIRED
    assert "Usage API read access" in snapshot.error
    assert not snapshot.metrics


def test_missing_key_skips_request(refresh):
    assert refresh(key=None).status == SnapshotStatus.AUTH_REQUIRED


def test_upgrade_keeps_existing_openai_org_and_respects_removal():
    org = {"id": "openai_api-work", "kind": "openai_api"}
    data = {"browser_accounts_version": 4, "browser_accounts": [org]}
    Config._migrate(data)
    assert data["browser_accounts"] == [org]
    assert data["browser_accounts_version"] == 5
    data["browser_accounts"].clear()
    Config._migrate(data)
    assert data["browser_accounts"] == []


@pytest.mark.parametrize("response", [
    _response({"unexpected": "body"}),
    _response({"data": [], "has_more": True}),
    _response({"data": [None], "has_more": False}),
    _response(status=302),
    _response(status=429),
    _response(status=500),
])
def test_failed_costs_never_report_zero(refresh, response):
    snapshot = refresh(response=response)
    assert snapshot.status == SnapshotStatus.ERROR
    assert not snapshot.metrics
