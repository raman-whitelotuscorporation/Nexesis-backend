"""Shared fixtures for the V1 integration test suite.

Run from the repo root:
    python -m pytest tests/v1 -q

All tests are read-only. No email, calendar event, document, message, or
Jira issue is modified during this suite.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
for entry in reversed([ROOT / "chat", ROOT / "sharedlib", ROOT / "user", ROOT / "session"]):
    rendered = str(entry)
    if rendered in sys.path:
        sys.path.remove(rendered)
    sys.path.insert(0, rendered)


# ---------------------------------------------------------------------------
# Shared test-data identifiers (reused across all 80 tests)
# ---------------------------------------------------------------------------

PROJECT_NAME        = "Project Atlas"
JIRA_ISSUE_KEY      = "PAY-123"
NONEXISTENT_JIRA    = "WLTEST-999999"
NONEXISTENT_SLACK   = "WLTEST-ANTARCTICA-999"
NONEXISTENT_SUBJECT = "Nexesis Antarctic Office Budget Approval"
NONEXISTENT_FILE    = "Nexesis Antarctic Office Budget Approval"
NONEXISTENT_EVENT   = "Nexesis Antarctic Office Approval Meeting"
TEST_ATTENDEE_EMAIL = "test.user@example.com"


# ---------------------------------------------------------------------------
# Plugin fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def email_plugin():
    from package.app.plugins.email.plugin import EmailPlugin
    return EmailPlugin()


@pytest.fixture(scope="session")
def google_cal_plugin():
    from package.app.plugins.google_cal.plugin import GoogleCalPlugin
    return GoogleCalPlugin()


@pytest.fixture(scope="session")
def google_drive_plugin():
    from package.app.plugins.google_drive.plugin import GoogleDrivePlugin
    return GoogleDrivePlugin()


@pytest.fixture(scope="session")
def jira_plugin():
    from package.app.plugins.jira.plugin import JiraPlugin
    return JiraPlugin()


@pytest.fixture(scope="session")
def slack_plugin():
    from package.app.plugins.slack.plugin import SlackPlugin
    return SlackPlugin()


@pytest.fixture(scope="session")
def teams_plugin():
    from package.app.plugins.teams.plugin import TeamsPlugin
    return TeamsPlugin()


# ---------------------------------------------------------------------------
# HTTP mock helpers
# ---------------------------------------------------------------------------

def make_response(status: int, body: dict | list | None = None):
    """Build a minimal mock httpx response."""
    r = MagicMock()
    r.status_code = status
    r.json = MagicMock(return_value=body if body is not None else {})
    return r


def empty_page(total: int = 0):
    return {
        "items": [],
        "total_known": total,
        "next_page_token": None,
        "truncated": False,
    }


def items_page(items: list, total: int | None = None):
    return {
        "items": items,
        "total_known": total if total is not None else len(items),
        "next_page_token": None,
        "truncated": False,
    }
