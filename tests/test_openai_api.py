import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import requests
from PyQt6.QtWidgets import QProgressBar, QPushButton

from aigauge.config import BrowserAccount, Config
from aigauge.models import SnapshotStatus
from aigauge.providers import openai_api
from aigauge.settings_dialog import SettingsDialog
from aigauge.widget import UsageWidget


NOW = datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
MONTH = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())
TODAY = int(datetime(2026, 12, 15, tzinfo=timezone.utc).timestamp())
NO_LIMIT = {"error": {"message": "No organization spend limit is configured."}}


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


def _limit_response(cents=10_000):
    return _response({
        "object": "organization.spend_limit",
        "threshold_amount": cents,
        "currency": "USD",
        "interval": "month",
        "enforcement": {"status": "enforcing"},
    })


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
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz)

    monkeypatch.setattr(openai_api, "datetime", FixedClock)

    def run(*, key="test-key", response=None, limit_response=None, budget=0):
        provider = openai_api.OpenAIApiProvider("openai_api-work", budget)

        def get_key(kind, account_id):
            assert (kind, account_id) == ("openai_api", "openai_api-work")
            return key

        def get(url, **kwargs):
            assert key
            assert kwargs["headers"]["Authorization"] == f"Bearer {key}"
            assert kwargs["allow_redirects"] is False
            if url == openai_api.OPENAI_SPEND_LIMIT_URL:
                if isinstance(limit_response, Exception):
                    raise limit_response
                return (
                    limit_response if limit_response is not None
                    else _response(NO_LIMIT, status=404)
                )
            assert url == openai_api.OPENAI_COSTS_URL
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

    config = Config()
    config.browser_accounts.append(BrowserAccount(id=snapshot.provider, kind="openai_api"))
    widget = UsageWidget(config)
    qtbot.addWidget(widget)
    widget.update_snapshot(snapshot, "OpenAI API (Work)")
    tile = widget._tiles[snapshot.provider]
    assert [row.label.text() for row in tile._rows] == [
        "Today $0.00", "Month to date $0.00",
    ]
    assert all(row.bar.isHidden() for row in tile._rows)
    chip = widget._summary_chip(snapshot.provider)
    qtbot.addWidget(chip)
    assert chip.text() == "OpenAI API Month to date $0.00"
    assert "Month to date $0.00" in chip.toolTip()


def test_openai_limit_takes_priority_and_drives_both_displays(qtbot, refresh):
    config = Config()
    account = BrowserAccount(id="openai_api-work", kind="openai_api")
    account.colors.green_color = "#178844"
    config.browser_accounts.append(account)
    snapshot = refresh(
        response=_response({
            "data": [_bucket(MONTH, 35), _bucket(TODAY, 2)],
            "has_more": False,
        }),
        limit_response=_limit_response(),
        budget=5000,
    )
    assert snapshot.status == SnapshotStatus.OK
    assert not any(metric.guard_eligible for metric in snapshot.metrics)

    widget = UsageWidget(config)
    qtbot.addWidget(widget)
    widget.update_snapshot(snapshot, "OpenAI API (Work)")
    tile = widget._tiles[snapshot.provider]
    today, month = tile._rows
    assert today.label.text() == "Today $2.00"
    assert today.bar.isHidden()
    assert month.label.text() == "Month to date $37.00 / $100.00"
    assert month.pct.text() == "37%"
    progress = month.bar.findChild(QProgressBar)
    assert progress.value() == 37
    assert "#178844" in progress.styleSheet()
    assert tile.status.text() == "OpenAI limit"
    chip = widget._summary_chip(snapshot.provider)
    qtbot.addWidget(chip)
    assert chip.text() == "OpenAI API 37%"
    assert "OpenAI limit" in chip.toolTip()


@pytest.mark.parametrize("limit_response", [
    _response(status=404),
    _response(status=500),
    _response({"unexpected": "body"}),
    _limit_response(0),
    requests.Timeout("internal connection details"),
])
@pytest.mark.parametrize("budget", [0, 2000])
def test_limit_failure_preserves_spend_and_uses_optional_fallback(refresh, limit_response, budget):
    snapshot = refresh(
        response=_response({"data": [_bucket(TODAY, 22)], "has_more": False}),
        limit_response=limit_response,
        budget=budget,
    )
    assert snapshot.status == SnapshotStatus.OK
    assert snapshot.error is None
    assert snapshot.metrics[0].label == "Today $22.00"
    month = snapshot.metrics[1]
    assert "Organization limit unavailable" in month.note
    if budget:
        assert month.label == "Month to date $22.00 / $20.00"
        assert month.percent_used == 110
        assert snapshot.metrics[2].label == "Manual budget"
        assert snapshot.metrics[2].in_header
        assert snapshot.metrics[3].label == "Organization limit unavailable"
    else:
        assert len(snapshot.metrics) == 2
        assert month.label == "Month to date $22.00"
        assert month.percent_used is None


def test_missing_limit_uses_manual_budget_without_error_note(refresh):
    snapshot = refresh(
        response=_response({"data": [], "has_more": False}), budget=1234,
    )
    assert snapshot.metrics[1].label == "Month to date $0.00 / $12.34"
    assert snapshot.metrics[1].percent_used == 0
    assert snapshot.metrics[2].label == "Manual budget"
    assert len(snapshot.metrics) == 3
    assert "Organization limit unavailable" not in snapshot.metrics[1].note


@pytest.mark.parametrize("budget", [0, 2000])
def test_limit_forbidden_explains_read_permission_without_hiding_costs(qtbot, refresh, budget):
    snapshot = refresh(
        response=_response({"data": [_bucket(TODAY, 10)], "has_more": False}),
        limit_response=_response({"error": {"message": "private request details"}}, status=403),
        budget=budget,
    )
    assert snapshot.status == SnapshotStatus.OK
    assert snapshot.metrics[0].label == "Today $10.00"
    assert snapshot.metrics[1].percent_used == (50 if budget else None)
    assert "HTTP 403" in snapshot.metrics[1].note
    assert "Set Organization Administration to Read" in snapshot.metrics[1].note
    assert "private request details" not in snapshot.metrics[1].note
    assert snapshot.metrics[-1].label == (
        "Limit access denied · Organization Administration → Read"
    )
    widget = UsageWidget(Config())
    qtbot.addWidget(widget)
    widget.update_snapshot(snapshot, "OpenAI API (Work)")
    tile = widget._tiles[snapshot.provider]
    assert tile._rows[-1].label.text() == "Limit access denied"
    assert tile._rows[-1].reset.text() == "Organization Administration → Read"


def test_settings_keeps_openai_budget_and_colors_per_organization(qtbot):
    config = Config()
    dialog = SettingsDialog(config)
    qtbot.addWidget(dialog)
    page = dialog.page_widget("openai_api")
    row = next(row for row in dialog._browser_account_rows if row.kind == "openai_api")
    assert row.name_edit.placeholderText() == "Tile name (optional)"
    assert any(button.text() == "Colors…" for button in row.findChildren(QPushButton))
    row.monthly_budget_spin.setValue(123.45)
    row.colors.yellow_max = 77
    next(button for button in page.findChildren(QPushButton)
         if button.text() == "Add another OpenAI API").click()
    dialog.apply_to(config)
    first, second = [account for account in config.browser_accounts if account.kind == "openai_api"]
    assert first.openai_monthly_budget_cents == 12_345
    assert first.colors.yellow_max == 77
    assert second.openai_monthly_budget_cents == 0
    assert second.colors.yellow_max == 79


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
