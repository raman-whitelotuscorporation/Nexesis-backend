"""Offline Gmail read regression tests; all provider responses are deterministic fixtures."""
from __future__ import annotations
import asyncio
import base64
import importlib.util
import sys
import types
from contextlib import asynccontextmanager

# The source archive intentionally does not bundle the adjacent sharedlib package.
# Provide import-only test doubles when it is absent; no application source is changed.
if importlib.util.find_spec("sharedlib") is None:
    _sharedlib = types.ModuleType("sharedlib")
    _sharedlib.__path__ = []
    _http_client = types.ModuleType("sharedlib.http_client")
    for _name in ("GMAIL_CLIENT", "JIRA_CLIENT", "TEAMS_CLIENT", "SLACK_CLIENT", "GOOGLE_DRIVE_CLIENT", "GOOGLE_CAL_CLIENT"):
        setattr(_http_client, _name, object())
    @asynccontextmanager
    async def _unused_pool(*args, **kwargs):
        raise RuntimeError("test must monkeypatch pooled_request_client")
        yield None
    _http_client.pooled_request_client = _unused_pool
    sys.modules["sharedlib"] = _sharedlib
    sys.modules["sharedlib.http_client"] = _http_client

import httpx
import pytest
from package.app.managers import gmail_client


def _b64(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode()).decode().rstrip("=")


@pytest.mark.parametrize(("mime", "source", "expected"), [
    ("text/plain", "plain text body", "plain text body"),
    ("text/html", "<html><head><title>t</title></head><body><h1>Hello</h1><p>World &amp; more</p><script>bad()</script></body></html>", "Hello\nWorld & more"),
    ("text/html", "<div>Keep this</div><style>.x{display:none}</style><div>And this</div>", "Keep this\nAnd this"),
    ("text/plain", "x" * 6000, "x" * 6000),
])
def test_body_extraction_handles_html_entities_hidden_content_and_long_bodies(mime, source, expected):
    payload = {"mimeType": mime, "body": {"data": _b64(source)}}
    assert gmail_client._extract_body(payload) == expected


def test_plain_text_parts_are_preferred_over_html_alternative():
    payload = {"mimeType": "multipart/alternative", "parts": [
        {"mimeType": "text/plain", "body": {"data": _b64("plain version")}},
        {"mimeType": "text/html", "body": {"data": _b64("<p>rich version</p>")}},
    ]}
    assert gmail_client._extract_body(payload) == "plain version"


def test_nested_multipart_text_parts_are_extracted():
    payload = {"mimeType": "multipart/mixed", "parts": [{"mimeType": "multipart/alternative", "parts": [
        {"mimeType": "text/plain", "body": {"data": _b64("nested text")}},
    ]}]}
    assert gmail_client._extract_body(payload) == "nested text"


def test_named_attachment_text_is_not_mistaken_for_body():
    payload = {"mimeType": "text/plain", "filename": "secrets.txt", "body": {"data": _b64("not body")}}
    assert gmail_client._extract_body(payload) == ""


class Response:
    def __init__(self, data, status=200, headers=None, url="https://gmail.googleapis.com/gmail/v1/users/me/messages"):
        self._data, self.status_code = data, status
        self.headers = headers or {}
        self.request = httpx.Request("GET", url)
        self.text = "fixture response"
    def json(self): return self._data
    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("fixture HTTP error", request=self.request,
                                        response=httpx.Response(self.status_code, request=self.request, text=self.text))


class GmailFixture:
    def __init__(self, ids=("m1", "m2"), *, next_token=None, fail_ids=(), fail_status=404):
        self.ids = list(ids); self.next_token = next_token; self.fail_ids = set(fail_ids); self.fail_status = fail_status
        self.calls = []; self.attempts = {}; self.params_seen = []
    async def get(self, url, **kwargs):
        self.calls.append(url); self.params_seen.append(kwargs.get("params") or {})
        if url.endswith("/users/me/messages"):
            params = kwargs.get("params") or {}
            token = params.get("pageToken")
            if token == "page-2":
                ids = ["m2"]
                return Response({"messages": [{"id": x} for x in ids], "resultSizeEstimate": 2}, url=url)
            body = {"messages": [{"id": x} for x in self.ids], "resultSizeEstimate": len(self.ids)}
            if self.next_token: body["nextPageToken"] = self.next_token
            return Response(body, url=url)
        mid = url.rsplit("/", 1)[-1]
        self.attempts[mid] = self.attempts.get(mid, 0) + 1
        if mid in self.fail_ids:
            return Response({"error": "missing"}, status=self.fail_status, url=url)
        if mid == "retry" and self.attempts[mid] < 2:
            return Response({"error": "temporary"}, status=503, url=url)
        return Response({"id": mid, "threadId": f"thread-{mid}", "snippet": f"snippet-{mid}", "payload": {
            "headers": [{"name": "From", "value": "Sender <sender@example.com>"},
                        {"name": "To", "value": "recipient@example.com"},
                        {"name": "Subject", "value": f"Subject {mid}"},
                        {"name": "Date", "value": "Fri, 23 Oct 2026 10:00:00 +0000"}],
            "mimeType": "text/plain", "body": {"data": _b64(f"Body for {mid}")}}}, url=url)


@pytest.fixture
def patch_gmail(monkeypatch):
    active = {"client": GmailFixture()}
    @asynccontextmanager
    async def pooled(*args, **kwargs): yield active["client"]
    async def token(*args, **kwargs): return "access-token"
    monkeypatch.setattr(gmail_client, "pooled_request_client", pooled)
    monkeypatch.setattr(gmail_client, "_get_valid_access_token", token)
    async def no_sleep(_): pass
    monkeypatch.setattr(gmail_client.asyncio, "sleep", no_sleep)
    return active


def run(coro): return asyncio.run(coro)


def test_paginated_search_preserves_ids_threads_content_and_cursor(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1",), next_token="page-2")
    result = run(gmail_client.search_emails_page(query='subject:"Project Update"', max_results=1, refresh_token="x"))
    assert [i["id"] for i in result["items"]] == ["m1"]
    assert result["items"][0]["threadId"] == "thread-m1"
    assert result["items"][0]["body"] == "Body for m1"
    assert result["next_page_token"] == "page-2" and result["truncated"] is True
    assert result["query"] == 'subject:"Project Update"'


def test_search_continuation_token_is_sent_to_provider(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1",), next_token="page-2")
    result = run(gmail_client.search_emails_page(query="invoice", page_token="page-2", refresh_token="x"))
    assert [i["id"] for i in result["items"]] == ["m2"]
    assert any(params.get("pageToken") == "page-2" for params in patch_gmail["client"].params_seen)


def test_metadata_listing_does_not_download_full_body(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1",))
    result = run(gmail_client.search_emails_page(query="invoice", include_body=False, refresh_token="x"))
    assert result["items"][0]["body"] == ""
    assert any(params.get("format") == "metadata" for params in patch_gmail["client"].params_seen)


def test_deleted_message_is_skipped_and_reported_not_silently_dropped(patch_gmail):
    # A 404 means the message vanished between listing and fetching.
    patch_gmail["client"] = GmailFixture(("m1", "missing"), fail_ids=("missing",))
    result = run(gmail_client.search_emails_page(query="invoice", max_results=2, refresh_token="x"))
    assert [i["id"] for i in result["items"]] == ["m1"]
    assert result["skipped_missing_ids"] == ["missing"]


def test_non_404_detail_failure_fails_the_page(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1", "broken"), fail_ids=("broken",), fail_status=403)
    with pytest.raises(httpx.HTTPStatusError):
        run(gmail_client.search_emails_page(query="invoice", max_results=2, refresh_token="x"))


def test_transient_503_is_retried_then_returns_message(patch_gmail):
    patch_gmail["client"] = GmailFixture(("retry",))
    result = run(gmail_client.search_emails_page(query="invoice", refresh_token="x"))
    assert result["items"][0]["id"] == "retry"
    assert patch_gmail["client"].attempts["retry"] == 2


def test_search_total_is_estimated_when_provider_has_unfinished_pages(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1",), next_token="page-2")
    result = run(gmail_client.search_emails_page(query="invoice", refresh_token="x"))
    assert result.get("total_known") is None
    assert result.get("total_estimate") == 1
    assert result.get("total_is_estimate") is True


def test_exhausted_single_page_search_can_report_exact_returned_total(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1", "m2"))
    result = run(gmail_client.search_emails_page(query="invoice", max_results=5, refresh_token="x"))
    assert result["total_known"] == 2
    assert result["total_is_estimate"] is False


def test_raw_gmail_date_and_subject_query_reaches_provider_unchanged(patch_gmail):
    patch_gmail["client"] = GmailFixture(("m1",))
    result = run(gmail_client.search_emails_page(query='after:2026/10/01 subject:"Quarterly Review"', refresh_token="x"))
    assert result["query"] == 'after:2026/10/01 subject:"Quarterly Review"'


def test_thread_fetch_returns_each_message_and_thread_id(monkeypatch, patch_gmail):
    class ThreadClient:
        async def get(self, url, **kwargs):
            return Response({"id": "t1", "messages": [
                {"id": "m1", "threadId": "t1", "payload": {"headers": [{"name": "Subject", "value": "one"}], "mimeType": "text/plain", "body": {"data": _b64("one body")}}},
                {"id": "m2", "threadId": "t1", "payload": {"headers": [{"name": "Subject", "value": "two"}], "mimeType": "text/plain", "body": {"data": _b64("two body")}}},
            ]}, url=url)
    @asynccontextmanager
    async def pooled(*args, **kwargs): yield ThreadClient()
    monkeypatch.setattr(gmail_client, "pooled_request_client", pooled)
    result = run(gmail_client.get_thread("t1", refresh_token="x"))
    assert result["message_count"] == 2
    assert [m["id"] for m in result["messages"]] == ["m1", "m2"]
    assert all(m["threadId"] == "t1" for m in result["messages"])
    assert result["messages"][0]["body"] == "one body"


def test_drafts_page_token_retrieves_the_requested_page(patch_gmail):
    class DraftClient:
        async def get(self, url, **kwargs):
            if url.endswith("/labels/DRAFT"):
                return Response({"messagesTotal": 3}, url=url)
            if url.endswith("/users/me/drafts"):
                params = kwargs.get("params") or {}
                assert params.get("pageToken") == "draft-page-2"
                return Response({"drafts": [{"id": "d2", "message": {"id": "m2"}}]}, url=url)
            mid = url.rsplit("/", 1)[-1]
            return Response({"id": mid, "threadId": "t2", "payload": {"headers": [{"name": "To", "value": "bob@example.com"}, {"name": "Subject", "value": "Second"}] }}, url=url)
    @asynccontextmanager
    async def pooled(*args, **kwargs): yield DraftClient()
    patch_gmail["pool_original"] = gmail_client.pooled_request_client
    # Local override scoped by monkeypatch fixture function's pytest runtime.
    import pytest
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        result = run(gmail_client.list_drafts(refresh_token="x", page_token="draft-page-2"))
    assert [x["id"] for x in result["drafts"]] == ["m2"]
    assert result["next_page_token"] is None
    assert result["total_known"] == 3


class ThreadSearchFixture:
    def __init__(self, pages, details):
        self.pages = list(pages)
        self.details = details
        self.calls = []
        self.params_seen = []

    async def get(self, url, **kwargs):
        params = kwargs.get("params") or {}
        self.calls.append(url)
        self.params_seen.append(dict(params))
        if url.endswith("/users/me/threads"):
            page_token = params.get("pageToken")
            for token, body in self.pages:
                if token == page_token:
                    return Response(body, url=url)
            return Response({"threads": [], "resultSizeEstimate": 0}, url=url)
        thread_id = url.rsplit("/", 1)[-1]
        if thread_id in self.details:
            return Response(self.details[thread_id], url=url)
        return Response({"error": "missing"}, status=404, url=url)


def _thread_detail(thread_id, messages):
    shaped = []
    for idx in range(messages):
        shaped.append({
            "id": f"{thread_id}-m{idx + 1}", "threadId": thread_id,
            "payload": {"headers": [
                {"name": "From", "value": f"sender{idx + 1}@example.com"},
                {"name": "Subject", "value": f"Subject {thread_id}"},
                {"name": "Date", "value": f"Fri, {idx + 1} Oct 2026 10:00:00 +0000"},
            ]},
        })
    return {"id": thread_id, "messages": shaped}


def test_conversation_search_filters_using_actual_thread_message_count(patch_gmail):
    fixture = ThreadSearchFixture(
        [(None, {"threads": [{"id": "single"}, {"id": "replied"}], "resultSizeEstimate": 2})],
        {"single": _thread_detail("single", 1), "replied": _thread_detail("replied", 3)},
    )

    @asynccontextmanager
    async def pooled(*args, **kwargs):
        yield fixture

    patch_gmail["client"] = fixture
    import pytest
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        result = run(gmail_client.search_conversations_page(query="in:anywhere", max_results=5, min_messages=3, refresh_token="x"))

    assert [item["threadId"] for item in result["items"]] == ["replied"]
    assert result["items"][0]["message_count"] == 3
    assert result["items"][0]["message_ids"] == ["replied-m1", "replied-m2", "replied-m3"]
    assert result["total_known"] is None
    assert any(params.get("format") == "metadata" for params in fixture.params_seen)
    assert all("has:reply" not in str(params.get("q", "")) for params in fixture.params_seen)


def test_conversation_cursor_preserves_overflow_thread_ids(patch_gmail):
    fixture = ThreadSearchFixture(
        [(None, {"threads": [{"id": "t1"}, {"id": "t2"}], "resultSizeEstimate": 2})],
        {"t1": _thread_detail("t1", 3), "t2": _thread_detail("t2", 4)},
    )

    @asynccontextmanager
    async def pooled(*args, **kwargs):
        yield fixture

    with __import__("pytest").MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        first = run(gmail_client.search_conversations_page(query="in:anywhere", max_results=1, min_messages=3, refresh_token="x"))
        assert [item["threadId"] for item in first["items"]] == ["t1"]
        assert first["next_page_token"]
        second = run(gmail_client.search_conversations_page(query="in:anywhere", max_results=1, page_token=first["next_page_token"], min_messages=3, refresh_token="x"))

    assert [item["threadId"] for item in second["items"]] == ["t2"]
    assert second["items"][0]["message_count"] == 4


def test_conversation_detail_failure_does_not_return_partial_success(patch_gmail):
    fixture = ThreadSearchFixture(
        [(None, {"threads": [{"id": "ok"}, {"id": "broken"}], "resultSizeEstimate": 2})],
        {"ok": _thread_detail("ok", 3)},
    )

    @asynccontextmanager
    async def pooled(*args, **kwargs):
        yield fixture

    with __import__("pytest").MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        with pytest.raises(httpx.HTTPStatusError):
            run(gmail_client.search_conversations_page(query="in:anywhere", max_results=5, refresh_token="x"))


def test_conversation_search_continues_provider_pages_without_skipping_threads(patch_gmail):
    fixture = ThreadSearchFixture(
        [
            (None, {"threads": [{"id": "page-one"}], "resultSizeEstimate": 2, "nextPageToken": "provider-page-2"}),
            ("provider-page-2", {"threads": [{"id": "page-two"}], "resultSizeEstimate": 2}),
        ],
        {"page-one": _thread_detail("page-one", 3), "page-two": _thread_detail("page-two", 3)},
    )

    @asynccontextmanager
    async def pooled(*args, **kwargs):
        yield fixture

    with __import__("pytest").MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        first = run(gmail_client.search_conversations_page(query="in:anywhere", max_results=1, min_messages=3, refresh_token="x"))
        assert [item["threadId"] for item in first["items"]] == ["page-one"]
        assert first["next_page_token"]
        second = run(gmail_client.search_conversations_page(query="in:anywhere", max_results=1, page_token=first["next_page_token"], min_messages=3, refresh_token="x"))

    assert [item["threadId"] for item in second["items"]] == ["page-two"]
    assert second["next_page_token"] is None
    assert any(params.get("pageToken") == "provider-page-2" for params in fixture.params_seen)


def test_profile_lookup_uses_only_the_gmail_read_endpoint(patch_gmail):
    class ProfileClient:
        def __init__(self):
            self.calls = []

        async def get(self, url, **kwargs):
            self.calls.append(("GET", url))
            return Response({
                "emailAddress": "qa@example.com",
                "messagesTotal": 42,
                "threadsTotal": 31,
                "historyId": "12345",
            }, url=url)

    client = ProfileClient()
    patch_gmail["client"] = client
    profile = run(gmail_client.get_profile(refresh_token="x"))
    assert profile["emailAddress"] == "qa@example.com"
    assert profile["messagesTotal"] == 42
    assert client.calls == [(
        "GET", "https://gmail.googleapis.com/gmail/v1/users/me/profile"
    )]


def test_thread_messages_are_sorted_by_internal_date(patch_gmail):
    class ThreadClient:
        async def get(self, url, **kwargs):
            return Response({"id": "t1", "messages": [
                {"id": "new", "threadId": "t1", "internalDate": "2000", "payload": {"headers": [{"name": "From", "value": "new@example.com"}, {"name": "Date", "value": "Fri, 23 Oct 2026 10:02:00 +0000"}], "mimeType": "text/plain", "body": {"data": _b64("new body")}}},
                {"id": "old", "threadId": "t1", "internalDate": "1000", "payload": {"headers": [{"name": "From", "value": "old@example.com"}, {"name": "Date", "value": "Fri, 23 Oct 2026 10:01:00 +0000"}], "mimeType": "text/plain", "body": {"data": _b64("old body")}}},
            ]}, url=url)

    @asynccontextmanager
    async def pooled(*args, **kwargs):
        yield ThreadClient()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gmail_client, "pooled_request_client", pooled)
        result = run(gmail_client.get_thread("t1", refresh_token="x"))

    assert [message["id"] for message in result["messages"]] == ["old", "new"]
    assert result["messages"][-1]["from"] == "new@example.com"
