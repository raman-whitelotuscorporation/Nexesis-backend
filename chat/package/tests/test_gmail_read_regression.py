"""Focused Gmail read-query regression cases: parser output and fail-closed ambiguity checks."""
from __future__ import annotations
from datetime import datetime, timezone
import pytest
from package.app.plugins.email import plugin as email_plugin


@pytest.mark.parametrize(("prompt", "expected"), [
    ("show my unread emails", "is:unread"),
    ("show read emails", "is:read"),
    ("find emails from alice@example.com", "from:alice@example.com"),
    ("find emails from John Smith about invoice", 'from:"John Smith" invoice'),
    ("find emails to Jordan Lee about planning", 'to:"Jordan Lee" planning'),
    ("find emails from \"A. Smith\" about the contract", 'from:"A. Smith" contract'),
    ('show emails with subject "Project Update"', 'subject:"Project Update"'),
    ('emails subject:"Quarterly Business Review"', 'subject:"Quarterly Business Review"'),
    ('from:alice@example.com subject:"Project Update" is:unread', 'from:alice@example.com subject:"Project Update" is:unread'),
    ('show emails in Updates', 'category:updates'),
    ('show emails in Promotions', 'category:promotions'),
    ('show emails in Social', 'category:social'),
    ('show emails with PDF attachments', 'has:attachment filename:pdf'),
    ('show emails with attachments', 'has:attachment'),
    ('show my starred emails', 'is:starred'),
    ('show important emails', 'is:important'),
    ('show emails from Alice after 2026-10-01', 'from:Alice after:2026/10/01'),
    ('show emails after 2026/10/01 before 2026/10/12', 'after:2026/10/01 before:2026/10/12'),
    ('show emails after October 1, 2026', 'after:2026/10/01'),
    ('show emails before 12 October 2026', 'before:2026/10/12'),
    ('show emails about "quarterly review"', '"quarterly review"'),
    ('show emails from last seven days', 'newer_than:7d'),
    ('emails from test@example.com in last seven days', 'from:test@example.com newer_than:7d'),
    ('show emails about Nexesis project', 'Nexesis project'),
    ('show inbox emails', 'in:inbox'),
    ('show sent emails', 'in:sent'),
    ('show emails in Trash', 'in:trash'),
    ('show all mail', 'in:anywhere'),
    ('show emails in Updates with subject "Project Update"', 'subject:"Project Update" category:updates'),
    ('show emails from:chandni subject:"Project Update"', 'from:chandni subject:"Project Update"'),
])
def test_query_translation_cases(prompt: str, expected: str) -> None:
    assert email_plugin.build_gmail_query(prompt) == expected


@pytest.mark.parametrize(("prompt", "expected_fragment"), [
    ("", "Which emails should I search for?"),
    ("show emails from", "Which sender should I search for?"),
    ("show emails sent to", "Which recipient should I search for?"),
    ("show emails subject", "What subject phrase should I search for?"),
    ("show emails about", "What topic or phrase should I search for?"),
    ("show emails after", "What start date should I use?"),
    ("show emails before", "What end date should I use?"),
    ('subject:"unfinished phrase', "close the quoted phrase or brace group"),
    ("from:", "is missing a value"),
    ("after:", "is missing a value"),
])
def test_ambiguous_or_incomplete_queries_request_clarification(prompt: str, expected_fragment: str) -> None:
    assert expected_fragment.casefold() in email_plugin._gmail_query_clarification(prompt).casefold()


def test_calendar_relative_date_is_stable_and_deterministic(monkeypatch) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 23, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(email_plugin, "datetime", FixedDateTime)
    assert email_plugin.build_gmail_query("emails received yesterday") == "after:2026/10/22 before:2026/10/23"
    assert email_plugin.build_gmail_query("emails from last week") == "after:2026/10/12 before:2026/10/19"
    assert email_plugin.build_gmail_query("emails from the last three days") == "newer_than:3d"
    assert email_plugin.build_gmail_query("Show me all emails received on 23rd october") == (
        "in:anywhere after:2026/10/23 before:2026/10/24"
    )
    assert email_plugin.build_gmail_query(
        "Show emails received between October 1 and October 15, 2026"
    ) == "after:2026/10/01 before:2026/10/16"
    assert email_plugin.build_gmail_query(
        "Show emails between 2026-10-01 and 2026-10-15"
    ) == "after:2026/10/01 before:2026/10/16"


def test_subject_update_does_not_accidentally_become_category_filter() -> None:
    assert email_plugin.build_gmail_query('show emails with subject "Product Update"') == 'subject:"Product Update"'


def test_raw_gmail_query_with_quotes_and_boolean_group_is_preserved() -> None:
    query = '{from:alice@example.com from:bob@example.com} subject:"red team" -is:spam'
    assert email_plugin.build_gmail_query(query) == query

@pytest.mark.parametrize(("provider", "model", "expected"), [
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free", True),
    ("OpenRouter", "nvidia/nemotron-3-super-120b-a12b", True),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free", True),
    ("openrouter", "openai/gpt-4.1", False),
    ("openai", "nvidia/nemotron-3-ultra-550b-a55b:free", False),
    ("", "nvidia/nemotron-3-ultra-550b-a55b:free", False),
])
def test_known_openrouter_models_use_json_mode_before_structured_output(provider, model, expected):
    from package.app.agent.planner_provider_policy import should_use_json_mode_only
    assert should_use_json_mode_only(provider, model) is expected


def test_reply_operator_is_translated_to_real_thread_search_intent() -> None:
    assert email_plugin._is_multiple_reply_search("has:reply") is True
    assert email_plugin._conversation_candidate_query("has:reply") == "in:anywhere"
    assert email_plugin._is_multiple_reply_search("Find email conversations with multiple replies") is True
    assert email_plugin._conversation_candidate_query(
        "Find email conversations with multiple replies from alice@example.com"
    ) == "from:alice@example.com"


def test_incomplete_paginated_search_is_not_reported_as_success(monkeypatch) -> None:
    import asyncio

    class Response:
        status_code = 200
        def json(self):
            return {
                "items": [{"id": "m1", "threadId": "t1", "from": "alice@example.com", "subject": "Demo", "date": "2026-10-23", "body": "body"}],
                "query": "is:unread", "total_known": None, "total_estimate": 40,
                "total_is_estimate": True, "next_page_token": "next-page", "truncated": True,
            }

    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, *_args, **_kwargs): return Response()

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query("show unread emails", user_id="u1"))
    assert result.status == "error"
    assert result.error_code == "incomplete_results"
    assert "next_page_token" in result.text.casefold()


def test_has_reply_uses_thread_search_endpoint_not_gmail_query_operator(monkeypatch) -> None:
    import asyncio

    seen = {}

    class Response:
        status_code = 200
        def json(self):
            return {
                "items": [{
                    "id": "m3", "threadId": "t1", "message_ids": ["m1", "m2", "m3"],
                    "message_count": 3, "from": "alice@example.com", "subject": "Project", "date": "2026-10-23",
                }],
                "query": "in:anywhere", "total_known": None, "next_page_token": None,
                "truncated": False, "completeness_note": "All threads examined.",
            }

    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, url, *, params=None, **_kwargs):
            seen["url"] = url
            seen["params"] = params
            return Response()

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query("has:reply", user_id="u1"))
    assert result.status == "ok"
    assert seen["url"].endswith("/gmail/threads/search/page")
    assert seen["params"]["query"] == "in:anywhere"
    assert seen["params"]["min_messages"] == 3
    assert "thread_id=t1" in result.text


def test_paginated_search_follows_page_token_and_returns_complete_results(monkeypatch) -> None:
    """A continuation token must trigger another request, not fail the agent step."""
    import asyncio

    seen_params = []

    class Response:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.text = ""

        def json(self):
            return self._payload

    responses = [
        Response({
            "items": [{"id": "m1", "threadId": "same-thread", "from": "alice@example.com", "subject": "One", "date": "2026-10-23", "body": "first"}],
            "query": "is:unread", "total_known": None, "total_estimate": 40,
            "total_is_estimate": True, "next_page_token": "cursor-2", "truncated": True,
        }),
        Response({
            "items": [{"id": "m2", "threadId": "same-thread", "from": "alice@example.com", "subject": "Two", "date": "2026-10-22", "body": "second"}],
            "query": "is:unread", "total_known": None, "total_estimate": 40,
            "total_is_estimate": True, "next_page_token": None, "truncated": False,
        }),
    ]

    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, _url, *, params=None, **_kwargs):
            seen_params.append(dict(params or {}))
            return responses.pop(0)

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query("show my unread emails", user_id="u1"))

    assert result.status == "ok"
    assert len(seen_params) == 2
    assert seen_params[0]["page_token"] == ""
    assert seen_params[1]["page_token"] == "cursor-2"
    # Message IDs, not thread IDs, are the deduplication identity for message searches.
    assert result.data["items"][0]["id"] == "m1"
    assert result.data["items"][1]["id"] == "m2"
    assert result.data["total_known"] == 2
    assert result.data["next_page_token"] is None
    assert result.data["truncated"] is False
    assert "exact total" in result.text


def test_later_page_http_failure_keeps_search_incomplete(monkeypatch) -> None:
    import asyncio

    class Response:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.text = "provider failure"

        def json(self): return self._payload

    responses = [
        Response({
            "items": [{"id": "m1", "threadId": "t1", "subject": "One"}],
            "query": "is:unread", "next_page_token": "cursor-2", "truncated": True,
        }),
        Response({}, status_code=503),
    ]

    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, *_args, **_kwargs): return responses.pop(0)

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query("show my unread emails", user_id="u1"))
    assert result.status == "error"
    assert result.error_code == "incomplete_results"
    assert result.data["next_page_token"] == "cursor-2"
    assert result.data["truncated"] is True
    assert "no complete result was returned" in result.text


def test_automatic_pagination_stops_at_bound_and_exposes_cursor(monkeypatch) -> None:
    import asyncio

    class Response:
        status_code = 200
        def __init__(self, token, index):
            self._token = token
            self._index = index
        def json(self):
            return {
                "items": [{"id": f"m{self._index}", "threadId": f"t{self._index}", "subject": "Demo"}],
                "query": "is:unread", "next_page_token": self._token, "truncated": bool(self._token),
            }

    calls = 0
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, _url, *, params=None, **_kwargs):
            nonlocal calls
            calls += 1
            return Response(f"cursor-{calls + 1}", calls)

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    monkeypatch.setattr(email_plugin, "_GMAIL_AUTO_PAGE_LIMIT", 2)
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query("show my unread emails", user_id="u1"))
    assert result.status == "error"
    assert result.error_code == "incomplete_results"
    assert calls == 2
    assert result.data["pages_fetched"] == 2
    assert result.data["next_page_token"] == "cursor-3"
    assert result.data["incomplete_reason"] == "page_limit_reached"


def test_multi_reply_search_follows_conversation_cursor(monkeypatch) -> None:
    import asyncio

    seen_params = []

    class Response:
        status_code = 200
        def __init__(self, payload): self._payload = payload
        def json(self): return self._payload

    responses = [
        Response({
            "items": [{"id": "m3", "threadId": "thread-1", "message_ids": ["m1", "m2", "m3"], "message_count": 3, "subject": "First"}],
            "query": "in:anywhere", "total_known": None, "next_page_token": "thread-cursor-2", "truncated": True,
        }),
        Response({
            "items": [{"id": "m6", "threadId": "thread-2", "message_ids": ["m4", "m5", "m6"], "message_count": 3, "subject": "Second"}],
            "query": "in:anywhere", "total_known": None, "next_page_token": None, "truncated": False,
        }),
    ]

    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def get(self, _url, *, params=None, **_kwargs):
            seen_params.append(dict(params or {}))
            return responses.pop(0)

    monkeypatch.setattr(email_plugin.httpx, "AsyncClient", lambda **_kwargs: Client())
    result = asyncio.run(email_plugin.EmailPlugin()._gmail_query(
        "Find email conversations with multiple replies", user_id="u1",
    ))

    assert result.status == "ok"
    assert len(seen_params) == 2
    assert seen_params[1]["page_token"] == "thread-cursor-2"
    assert [item["threadId"] for item in result.data["items"]] == ["thread-1", "thread-2"]
    assert result.data["total_known"] == 2
    assert result.data["next_page_token"] is None
