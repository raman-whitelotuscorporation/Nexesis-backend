from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# This isolated service suite is also runnable from integrations/ without an
# editable install; keep its path setup here instead of replacing shared fixtures.

ROOT = Path(__file__).resolve().parents[3]
for _candidate in (ROOT / "integrations", ROOT / "sharedlib"):
    _rendered = str(_candidate)
    if _rendered in sys.path:
        sys.path.remove(_rendered)
    sys.path.insert(0, _rendered)

import httpx
import pytest
import pytest_asyncio

from package.app.managers import gmail_client, google_cal_client, google_drive_client, jira_client, slack_client, teams_client
from package.app.models.pagination import google_page, graph_page, require_graph_next_link
from package.app.models.provider_capabilities import CapabilityNotAvailable, clamp_limit, page_result
from sharedlib.http_client import (
    GMAIL_CLIENT, GOOGLE_CAL_CLIENT, GOOGLE_DRIVE_CLIENT, JIRA_CLIENT, SLACK_CLIENT,
)


class FakeResponse:
    def __init__(self, payload, *, status_code=200, url="https://provider.test/resource"):
        self._payload = payload
        self.status_code = status_code
        self.url = url
        self.text = "fake response"
        self.request = httpx.Request("GET", url)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            response = httpx.Response(self.status_code, request=self.request, text=self.text)
            raise httpx.HTTPStatusError("fake HTTP error", request=self.request, response=response)


class FakeAsyncClient:
    def __init__(self, handler, *args, **kwargs):
        self.handler = handler
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def request(self, method, url, **kwargs):
        self.calls.append((method.upper(), str(url), kwargs))
        result = self.handler(method.upper(), str(url), kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    async def get(self, url, **kwargs):
        return await self.request("GET", url, **kwargs)

    async def post(self, url, **kwargs):
        return await self.request("POST", url, **kwargs)

    async def put(self, url, **kwargs):
        return await self.request("PUT", url, **kwargs)

    async def patch(self, url, **kwargs):
        return await self.request("PATCH", url, **kwargs)

    async def delete(self, url, **kwargs):
        return await self.request("DELETE", url, **kwargs)


def _patch_httpx(monkeypatch, module, handler):
    """Inject the fake transport into the pooled manager used by this module."""
    fake = FakeAsyncClient(handler)
    managers = {
        gmail_client: GMAIL_CLIENT,
        google_cal_client: GOOGLE_CAL_CLIENT,
        google_drive_client: GOOGLE_DRIVE_CLIENT,
        jira_client: JIRA_CLIENT,
        slack_client: SLACK_CLIENT,
    }
    manager = managers.get(module)
    if manager is None:
        raise AssertionError(f"No pooled HTTP manager configured for {module.__name__}")

    async def get_client():
        return fake

    monkeypatch.setattr(manager, "get_client", get_client)
    return fake


def test_shared_page_contract_limits_and_typed_unavailable():
    assert page_result([], total_known=0) == {
        "items": [], "total_known": 0, "next_page_token": None, "truncated": False,
    }
    assert clamp_limit("1", default=20, maximum=100) == 1
    assert clamp_limit(1000, default=20, maximum=100) == 100
    with pytest.raises(ValueError):
        clamp_limit(0)
    capability = CapabilityNotAvailable("provider.search", "Required OAuth scope is absent")
    assert capability.as_result() == {
        "capability_not_available": True,
        "capability": "provider.search",
        "reason": "Required OAuth scope is absent",
    }


def test_google_and_graph_pagination_helpers_and_safe_next_link():
    google = google_page({"files": [{"id": "1"}], "nextPageToken": "page-2"}, "files")
    assert google["items"] == [{"id": "1"}]
    assert google["next_page_token"] == "page-2" and google["truncated"] is True
    graph = graph_page({"value": [{"id": "2"}], "@odata.nextLink": "https://graph.microsoft.com/v1.0/me?$skiptoken=x"})
    assert graph["items"] == [{"id": "2"}]
    assert graph["next_page_token"].startswith("https://graph.microsoft.com/")
    assert require_graph_next_link("https://graph.microsoft.com/v1.0/me?$skiptoken=x").startswith("https://")
    for malicious in ("http://graph.microsoft.com/path", "https://evil.example/steal", "//evil.example"):
        with pytest.raises(ValueError):
            require_graph_next_link(malicious)


def test_jira_jql_builder_escapes_values_and_rejects_bad_filters():
    jql = jira_client.build_jql(
        project="QA_2", status='In "Review"', assignee="a\\b@example.com", text='error "500"',
        updated_after="2026-10-01", updated_before="2026-10-13",
    )
    assert "project = QA_2" in jql
    assert 'status = "In \\"Review\\""' in jql
    assert "updated >= \"2026-10-01\"" in jql
    # updated_before is inclusive of the whole day, so JQL uses an exclusive next-day bound.
    assert "updated < \"2026-10-14\"" in jql
    assert jql.endswith("ORDER BY updated DESC")
    with pytest.raises(ValueError):
        jira_client.build_jql(project="X OR project is not EMPTY")
    with pytest.raises(ValueError):
        jira_client.build_jql(updated_after="2026-10-14", updated_before="2026-10-13")
    assert jira_client.build_jql() == "project is not EMPTY ORDER BY updated DESC"


@pytest.mark.asyncio
async def test_jira_fake_http_cursor_pagination_and_filter_query(monkeypatch):
    monkeypatch.setattr(jira_client.settings, "JIRA_EMAIL", "qa@example.com")
    monkeypatch.setattr(jira_client.settings, "JIRA_API_TOKEN", "test-token")
    def handler(method, url, kwargs):
        assert method == "GET" and url.endswith("/search/jql")
        params = kwargs["params"]
        assert params["maxResults"] == 1
        assert params["nextPageToken"] == "jira-cursor-2"
        assert "project = QA" in params["jql"] and "text ~ \"cache miss\"" in params["jql"]
        return FakeResponse({"issues": [{"key": "QA-2", "fields": {"summary": "Issue", "status": {"name": "Open"}}}], "nextPageToken": "jira-cursor-3"}, url=url)

    fake = _patch_httpx(monkeypatch, jira_client, handler)
    result = await jira_client.list_issues_page(project="QA", text="cache miss", limit=1, page_token="jira-cursor-2", base_url="https://jira.example")
    assert result["items"][0]["key"] == "QA-2"
    assert result["next_page_token"] == "jira-cursor-3" and result["truncated"] is True
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_drive_combined_query_and_page_boundary(monkeypatch):
    def handler(method, url, kwargs):
        assert url.endswith("/files")
        params = kwargs["params"]
        assert params["pageSize"] == 1 and params["pageToken"] == "drive-page-2"
        q = params["q"]
        assert "name contains 'quarterly report'" in q
        assert "mimeType = 'application/pdf'" in q
        assert "sharedWithMe" in q and "starred = true" in q and "'folder-1' in parents" in q
        assert "modifiedTime > '2026-10-01T00:00:00Z'" in q
        return FakeResponse({"files": [{"id": "f1", "name": "quarterly report.pdf"}], "nextPageToken": "drive-page-3"}, url=url)

    fake = _patch_httpx(monkeypatch, google_drive_client, handler)
    result = await google_drive_client.list_files_page(
        "token", text="quarterly report", file_type="pdf", modified_after="2026-10-01",
        shared_with_me=True, starred=True, folder_id="folder-1", limit=1, page_token="drive-page-2",
    )
    assert result["items"][0]["id"] == "f1"
    assert result["next_page_token"] == "drive-page-3"
    assert len(fake.calls) == 1


def test_drive_query_escaping_and_invalid_date_ranges():
    query = google_drive_client.build_drive_query(text="O'Reilly\\folder", file_type="folder", folder_id="parent")
    assert "O\\'Reilly\\\\folder" in query
    assert "mimeType = 'application/vnd.google-apps.folder'" in query
    media_query = google_drive_client.build_drive_query(file_type="image")
    assert "mimeType contains" not in media_query and "image/jpeg" in media_query and "image/png" in media_query
    with pytest.raises(ValueError):
        google_drive_client.build_drive_query(modified_after="2026-10-20", modified_before="2026-10-19")
    with pytest.raises(ValueError):
        google_drive_client.build_drive_query(file_type="unknown")


@pytest.mark.asyncio
async def test_slack_native_search_pagination(monkeypatch):
    def handler(method, url, kwargs):
        assert url.endswith("/search.messages")
        assert kwargs["params"]["page"] == 2 and kwargs["params"]["count"] == 1
        return FakeResponse({"ok": True, "messages": {
            "matches": [{"text": "matching", "ts": "100", "channel": {"id": "C1", "name": "qa"}}],
            "total": 3, "pagination": {"page_count": 3},
        }}, url=url)

    fake = _patch_httpx(monkeypatch, slack_client, handler)
    result = await slack_client.search_messages_page("matching", token="user-token", limit=1, page_token="2")
    assert result["items"][0]["channel_name"] == "qa"
    assert result["next_page_token"] == "3" and result["truncated"] is True
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_slack_missing_scope_falls_back_to_bounded_history_and_pages(monkeypatch):
    call_count = {"api": 0}

    def handler(method, url, kwargs):
        if url.endswith("/search.messages"):
            call_count["api"] += 1
            return FakeResponse({"ok": False, "error": "missing_scope"}, url=url)
        raise AssertionError(f"Unexpected HTTP URL: {url}")

    _patch_httpx(monkeypatch, slack_client, handler)
    async def channels(*, token="", limit=20, page_token="", user_id=""):
        return {"items": [{"id": "C1", "name": "qa"}], "total_known": None, "next_page_token": None, "truncated": False}
    async def history(channel, limit=10, token="", page_token="", user_id=""):
        return {"items": [
            {"text": "matching message one", "ts": "1", "user": "u"},
            {"text": "matching message two", "ts": "2", "user": "u"},
            {"text": "matching message three", "ts": "3", "user": "u"},
        ], "truncated": False}
    monkeypatch.setattr(slack_client, "list_channels_page", channels)
    monkeypatch.setattr(slack_client, "get_channel_history_page", history)
    page1 = await slack_client.search_messages_page("matching", token="bot-token", limit=1, page_token="")
    page2 = await slack_client.search_messages_page("matching", token="bot-token", limit=1, page_token=page1["next_page_token"] or "1")
    assert page1["items"][0]["ts"] == "1"
    assert page2["items"][0]["ts"] == "2"
    assert page1["search_method"] == "bounded_history_scan"
    assert page1["truncated"] is True
    assert call_count["api"] == 1


def test_gmail_query_filters_and_reversed_range():
    built = gmail_client.build_gmail_query_filters("from:ops@example.com", unread=True, label="INBOX", after="2026-10-01", before="2026-10-13")
    assert "from:ops@example.com" in built and "is:unread" in built and "label:INBOX" in built
    assert "after:2026/10/01" in built and "before:2026/10/13" in built
    with pytest.raises(ValueError):
        gmail_client.build_gmail_query_filters(after="2026-10-14", before="2026-10-13")
    with pytest.raises(ValueError):
        gmail_client.build_gmail_query_filters(label="INBOX OR from:attacker")


@pytest.mark.asyncio
async def test_gmail_search_honors_max_results_page_token_and_unread(monkeypatch):
    now = datetime.now(timezone.utc)

    def handler(method, url, kwargs):
        if url.endswith("/users/me/messages"):
            params = kwargs["params"]
            assert params["maxResults"] == 1
            assert params["pageToken"] == "gmail-cursor-2"
            assert "is:unread" in params["q"]
            return FakeResponse({"messages": [{"id": "m2"}], "nextPageToken": "gmail-cursor-3", "resultSizeEstimate": 4}, url=url)
        if url.endswith("/users/me/messages/m2"):
            return FakeResponse({"id": "m2", "threadId": "t2", "snippet": "s", "payload": {"headers": [{"name": "Subject", "value": "Subject"}] }}, url=url)
        raise AssertionError(f"Unexpected Gmail URL: {url}")

    fake = _patch_httpx(monkeypatch, gmail_client, handler)
    result = await gmail_client.search_emails_page(query="meeting", unread=True, max_results=1, page_token="gmail-cursor-2", access_token="access", expires_at=now + timedelta(hours=1))
    assert result["items"][0]["id"] == "m2"
    assert result["next_page_token"] == "gmail-cursor-3" and result["truncated"] is True
    assert len(fake.calls) == 2


@pytest.mark.asyncio
async def test_gmail_labels_synthetic_pagination_handles_multiple_pages(monkeypatch):
    now = datetime.now(timezone.utc)
    def handler(method, url, kwargs):
        assert url.endswith("/users/me/labels")
        return FakeResponse({"labels": [{"id": f"L{i}", "name": f"Label {i}"} for i in range(25)]}, url=url)
    _patch_httpx(monkeypatch, gmail_client, handler)
    first = await gmail_client.list_labels_page(limit=10, access_token="access", expires_at=now + timedelta(hours=1))
    assert len(first["items"]) == 10
    assert first["total_known"] == 25 and first["truncated"] is True and first["next_page_token"]
    second = await gmail_client.list_labels_page(limit=10, page_token=first["next_page_token"], access_token="access", expires_at=now + timedelta(hours=1))
    third = await gmail_client.list_labels_page(limit=10, page_token=second["next_page_token"], access_token="access", expires_at=now + timedelta(hours=1))
    assert [item["id"] for item in second["items"]] == [f"L{i}" for i in range(10, 20)]
    assert len(third["items"]) == 5 and third["next_page_token"] is None and third["truncated"] is False
    with pytest.raises(ValueError):
        await gmail_client.list_labels_page(limit=10, page_token="invalid-cursor", access_token="access", expires_at=now + timedelta(hours=1))


@pytest.mark.asyncio
async def test_calendar_page_has_no_ten_item_cap_and_requires_aware_bounds(monkeypatch):
    def handler(method, url, kwargs):
        assert url.endswith("/calendars/primary/events")
        assert kwargs["params"]["maxResults"] == 17
        assert kwargs["params"]["pageToken"] == "calendar-cursor-2"
        return FakeResponse({"items": [{"id": "e1"}], "nextPageToken": "calendar-cursor-3", "totalItems": 31}, url=url)
    fake = _patch_httpx(monkeypatch, google_cal_client, handler)
    result = await google_cal_client.list_events_page("access", max_results=17, page_token="calendar-cursor-2")
    assert result["next_page_token"] == "calendar-cursor-3"
    assert result["total_known"] == 31 and result["truncated"] is True
    with pytest.raises(ValueError):
        await google_cal_client.list_events_page("access", time_min="2026-10-13T10:00:00", time_max="2026-10-13T11:00:00+00:00")
    assert len(fake.calls) == 1


def test_calendar_creation_uses_user_timezone_and_never_defaults_naive_to_utc():
    payload = {"summary": "Meeting", "start": {"dateTime": "2026-11-02T09:30:00"}, "end": {"dateTime": "2026-11-02T10:30:00"}}
    result = google_cal_client.normalize_event_times(payload, "America/New_York")
    assert result["start"]["timeZone"] == "America/New_York"
    assert result["start"]["dateTime"] == "2026-11-02T09:30:00-05:00"  # explicit offset, never guessed
    with pytest.raises(ValueError):
        google_cal_client.normalize_event_times(payload, "")


def test_calendar_refuses_to_guess_ambiguous_or_nonexistent_dst_times():
    # 2026-11-01 01:30 happens twice in New York; 2026-03-08 02:30 never happens.
    ambiguous = {"summary": "M", "start": {"dateTime": "2026-11-01T01:30:00"}, "end": {"dateTime": "2026-11-01T02:30:00"}}
    with pytest.raises(ValueError, match="ambiguous"):
        google_cal_client.normalize_event_times(ambiguous, "America/New_York")
    gap = {"summary": "M", "start": {"dateTime": "2026-03-08T02:30:00"}, "end": {"dateTime": "2026-03-08T03:30:00"}}
    with pytest.raises(ValueError, match="gap"):
        google_cal_client.normalize_event_times(gap, "America/New_York")


@pytest.mark.asyncio
async def test_teams_graph_pagination_follows_only_graph_next_link(monkeypatch):
    now = datetime.now(timezone.utc)
    next_link = "https://graph.microsoft.com/v1.0/me/joinedTeams?$skiptoken=next"
    fake = FakeAsyncClient(lambda method, url, kwargs: FakeResponse({"value": [{"id": "t2"}], "@odata.nextLink": next_link}, url=url))
    async def get_client():
        return fake
    monkeypatch.setattr(teams_client.TEAMS_CLIENT, "get_client", get_client)
    first = await teams_client.list_teams_page("access", limit=1)
    assert first["next_page_token"] == next_link and first["truncated"] is True
    second = await teams_client.list_teams_page("access", limit=1, page_token=next_link)
    assert second["items"] == [{"id": "t2"}]
    assert fake.calls[0][2]["params"]["$top"] == 1
    assert fake.calls[1][1] == next_link
    with pytest.raises(ValueError):
        await teams_client.list_teams_page("access", page_token="https://evil.example/steal")


@pytest.mark.asyncio
async def test_teams_user_lookup_supports_arbitrary_user_id(monkeypatch):
    fake = FakeAsyncClient(lambda method, url, kwargs: FakeResponse({"id": "user-id", "displayName": "Test User"}, url=url))
    async def get_client():
        return fake
    monkeypatch.setattr(teams_client.TEAMS_CLIENT, "get_client", get_client)
    result = await teams_client.get_user_info("access", "test.user@example.com")
    assert result["displayName"] == "Test User"
    assert fake.calls[0][1].endswith("/users/test.user%40example.com")


@pytest.mark.asyncio
async def test_teams_search_without_team_id_uses_bounded_cross_team_search(monkeypatch):
    async def teams_page(token, limit=20, page_token=""):
        return {"items": [{"id": "team-1", "displayName": "QA"}], "truncated": False}
    async def channels_page(team_id, token, limit=20, page_token=""):
        return {"items": [{"id": "channel-1", "displayName": "Testing"}], "truncated": False}
    async def messages_page(team_id, channel_id, token, top=50, page_token=""):
        return {"items": [{"id": "msg-1", "text": "The build failed", "sender": "A", "createdDateTime": "2026-10-12T10:00:00Z"}], "truncated": False}
    monkeypatch.setattr(teams_client, "list_teams_page", teams_page)
    monkeypatch.setattr(teams_client, "list_channels_page", channels_page)
    monkeypatch.setattr(teams_client, "get_channel_messages_page", messages_page)
    result = await teams_client.search_messages_page("build failed", "access", after="2026-10-12", before="2026-10-13", limit=1)
    assert result["items"][0]["team_id"] == "team-1"
    assert result["items"][0]["channel_id"] == "channel-1"
    assert result["search_method"] == "bounded_channel_history_scan"
    with pytest.raises(ValueError):
        await teams_client.search_messages_page("build failed", "access", after="2026-10-14", before="2026-10-13")


@pytest.mark.asyncio
@pytest.mark.parametrize("count,has_more", [(0, False), (1, False), (3, False), (4, True)])
async def test_drive_pagination_boundaries_zero_one_limit_and_limit_plus_one(monkeypatch, count, has_more):
    limit = 3
    returned = min(count, limit)
    payload = {"files": [{"id": str(i)} for i in range(returned)]}
    if has_more:
        payload["nextPageToken"] = "next-page"

    def handler(method, url, kwargs):
        assert kwargs["params"]["pageSize"] == limit
        return FakeResponse(payload, url=url)

    _patch_httpx(monkeypatch, google_drive_client, handler)
    result = await google_drive_client.list_files_page("access", limit=limit)
    assert len(result["items"]) == returned
    assert result["truncated"] is has_more
    assert result["next_page_token"] == ("next-page" if has_more else None)


@pytest.mark.asyncio
async def test_gmail_attachment_download_is_reachable_and_returns_metadata(monkeypatch):
    now = datetime.now(timezone.utc)

    def handler(method, url, kwargs):
        assert url.endswith("/users/me/messages/message-1/attachments/attachment-1")
        assert kwargs["headers"]["Authorization"] == "Bearer access"
        return FakeResponse({"size": 3, "data": "YWJj"}, url=url)

    fake = _patch_httpx(monkeypatch, gmail_client, handler)
    result = await gmail_client.download_attachment(
        "message-1", "attachment-1", access_token="access", expires_at=now + timedelta(hours=1)
    )
    assert result == {"attachment_id": "attachment-1", "message_id": "message-1", "size": 3, "data": "YWJj"}
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_teams_permission_denial_is_a_typed_capability_result(monkeypatch):
    fake = FakeAsyncClient(lambda method, url, kwargs: FakeResponse({"error": {"code": "Forbidden"}}, status_code=403, url=url))
    async def get_client():
        return fake
    monkeypatch.setattr(teams_client.TEAMS_CLIENT, "get_client", get_client)
    with pytest.raises(CapabilityNotAvailable) as caught:
        await teams_client.search_messages_page("build failed", "access")
    assert caught.value.as_result()["capability_not_available"] is True
    assert "HTTP 403" in caught.value.reason


@pytest.mark.asyncio
async def test_teams_arbitrary_user_lookup_permission_denial_is_typed(monkeypatch):
    fake = FakeAsyncClient(lambda method, url, kwargs: FakeResponse({"error": {"code": "Forbidden"}}, status_code=403, url=url))
    async def get_client():
        return fake
    monkeypatch.setattr(teams_client.TEAMS_CLIENT, "get_client", get_client)
    with pytest.raises(CapabilityNotAvailable) as caught:
        await teams_client.get_user_info("access", "person@example.com")
    assert caught.value.as_result()["capability"] == "teams.get_user_info"


def test_slack_retry_after_is_parsed_defensively():
    class R:
        def __init__(self, headers): self.headers = headers
    assert slack_client._retry_after_seconds(R({"Retry-After": "7"})) == 7
    assert slack_client._retry_after_seconds(R({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})) == 1
    assert slack_client._retry_after_seconds(R({})) == 1
    assert slack_client._retry_after_seconds(object()) == 1
