"""Jira Cloud REST API v3 client with validated JQL filters and pagination."""
from __future__ import annotations

import logging
import re
from base64 import b64encode
from datetime import date, timedelta
from typing import Any

import httpx
from sharedlib.http_client import JIRA_CLIENT, pooled_request_client
from package.app.settings import settings
from package.app.models.provider_capabilities import (
    clamp_limit,
    decode_cursor,
    encode_cursor,
    page_result,
)
from package.app.managers.cache import cache_get, cache_set

logger = logging.getLogger(__name__)

_ATLASSIAN_API = "https://api.atlassian.com"
_PROJECT_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,99}$")
_ISSUE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,99}-[1-9][0-9]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# ── ADF → plain text ──────────────────────────────────────────────────────────

def adf_to_text(node: Any, _depth: int = 0) -> str:
    """Convert an Atlassian Document Format node to readable plain text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    ntype = node.get("type", "")
    content = node.get("content") or []
    attrs = node.get("attrs") or {}

    if ntype == "text":
        text = node.get("text", "")
        marks = node.get("marks") or []
        for mark in marks:
            if mark.get("type") == "link":
                href = (mark.get("attrs") or {}).get("href", "")
                if href:
                    text = f"{text} ({href})"
        return text

    if ntype == "mention":
        return attrs.get("text") or attrs.get("id") or "@mention"

    if ntype == "hardBreak":
        return "\n"

    if ntype == "inlineCard":
        return attrs.get("url", "")

    children = [adf_to_text(c, _depth) for c in content]

    if ntype == "doc":
        return "\n".join(p for p in children if p).strip()

    if ntype == "paragraph":
        return "".join(children)

    if ntype in ("heading",):
        level = attrs.get("level", 1)
        prefix = "#" * int(level) + " "
        return prefix + "".join(children)

    if ntype == "bulletList":
        lines = []
        for item in content:
            item_text = adf_to_text(item, _depth + 1).strip()
            lines.append(f"{'  ' * _depth}• {item_text}")
        return "\n".join(lines)

    if ntype == "orderedList":
        lines = []
        for idx, item in enumerate(content, 1):
            item_text = adf_to_text(item, _depth + 1).strip()
            lines.append(f"{'  ' * _depth}{idx}. {item_text}")
        return "\n".join(lines)

    if ntype == "listItem":
        parts = [adf_to_text(c, _depth) for c in content]
        return "\n".join(p for p in parts if p)

    if ntype == "codeBlock":
        lang = attrs.get("language", "")
        code = "".join(adf_to_text(c, _depth) for c in content)
        header = f"```{lang}" if lang else "```"
        return f"{header}\n{code}\n```"

    if ntype == "blockquote":
        inner = "\n".join(adf_to_text(c, _depth) for c in content)
        return "\n".join("> " + line for line in inner.splitlines())

    if ntype == "rule":
        return "---"

    if ntype == "table":
        rows = []
        for row in content:
            cells = [adf_to_text(c, _depth).strip() for c in (row.get("content") or [])]
            rows.append(" | ".join(cells))
        return "\n".join(rows)

    if ntype in ("tableRow", "tableCell", "tableHeader"):
        return "\n".join(adf_to_text(c, _depth) for c in content)

    if ntype == "panel":
        inner = "\n".join(adf_to_text(c, _depth) for c in content)
        panel_type = attrs.get("panelType", "")
        prefix = f"[{panel_type.upper()}] " if panel_type else ""
        return prefix + inner

    # fallback: join children
    return "\n".join(p for p in children if p)


def _headers(token: str = "", email: str = "", api_token: str = "") -> dict:
    if token:
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
    e = email or settings.JIRA_EMAIL
    t = api_token or settings.JIRA_API_TOKEN
    if not e or not t:
        raise ValueError("Jira is not configured: JIRA_EMAIL and JIRA_API_TOKEN must be set")
    return {
        "Authorization": "Basic " + b64encode(f"{e}:{t}".encode()).decode(),
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _base(base_url: str = "", cloud_id: str = "") -> str:
    if cloud_id:
        return f"{_ATLASSIAN_API}/ex/jira/{cloud_id}/rest/api/3"
    return f"{(base_url or settings.JIRA_BASE_URL).rstrip('/')}/rest/api/3"


def _jql_string(value: str, label: str, *, max_length: int = 500) -> str:
    text = str(value).strip()
    if not text or len(text) > max_length or any(ord(ch) < 32 for ch in text):
        raise ValueError(f"Invalid Jira {label}")
    # JQL quoted string escaping: first escape backslashes, then double quotes.
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _date_bound(value: str | None, label: str) -> str | None:
    if value in (None, ""):
        return None
    candidate = str(value).strip()
    if not _DATE_RE.fullmatch(candidate):
        raise ValueError(f"Jira {label} must use YYYY-MM-DD")
    try:
        date.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"Jira {label} is not a valid date") from exc
    return candidate


_STATUS_CATEGORY_MAP = {
    "todo":        "statusCategory = \"To Do\"",
    "to do":       "statusCategory = \"To Do\"",
    "in progress": "statusCategory = \"In Progress\"",
    "inprogress":  "statusCategory = \"In Progress\"",
    "done":        "statusCategory = \"Done\"",
    "open":        "statusCategory != \"Done\"",
}


def build_jql(
    *,
    project: str = "",
    status: str = "",
    assignee: str = "",
    text: str = "",
    updated_after: str = "",
    updated_before: str = "",
    issue_type: str = "",
    unassigned: bool = False,
    status_category: str = "",
) -> str:
    """Build validated JQL; no user value is spliced in as raw syntax."""
    clauses: list[str] = []
    if project:
        project = str(project).strip().upper()
        if not _PROJECT_KEY_RE.fullmatch(project):
            raise ValueError("Invalid Jira project key")
        clauses.append(f"project = {project}")
    if issue_type:
        clauses.append(f"issuetype = {_jql_string(issue_type, 'issue_type', max_length=128)}")
    if unassigned:
        clauses.append("assignee is EMPTY")
    elif assignee:
        # Plugin sends either the literal text "currentUser()" or a raw account id.
        assignee = str(assignee).strip()
        if assignee == "currentUser()":
            clauses.append("assignee = currentUser()")
        elif re.fullmatch(r"[A-Za-z0-9:_-]{10,}", assignee):
            clauses.append(f'assignee = "{assignee}"')
        else:
            clauses.append(f"assignee = {_jql_string(assignee, 'assignee', max_length=254)}")
    if status_category:
        sc_key = status_category.strip().lower()
        sc_clause = _STATUS_CATEGORY_MAP.get(sc_key)
        if sc_clause is None:
            raise ValueError(f"Unknown status_category '{status_category}'; use: To Do, In Progress, Done, open")
        clauses.append(sc_clause)
    elif status:
        clauses.append(f"status = {_jql_string(status, 'status', max_length=128)}")
    if text:
        clauses.append(f"text ~ {_jql_string(text, 'text query', max_length=500)}")
    after = _date_bound(updated_after, "updated_after")
    before = _date_bound(updated_before, "updated_before")
    if after and before and after > before:
        raise ValueError("updated_after must not be later than updated_before")
    if after:
        clauses.append(f'updated >= "{after}"')
    if before:
        clauses.append(f'updated < "{date.fromisoformat(before) + timedelta(days=1)}"')
    if not clauses:
        return "project is not EMPTY ORDER BY updated DESC"
    return " AND ".join(clauses) + " ORDER BY updated DESC"


def _issue_view(issue: dict, browse_base: str, *, include_description: bool = True) -> dict:
    fields = issue.get("fields", {}) or {}
    result = {
        "key": issue.get("key", ""),
        "summary": fields.get("summary", ""),
        "status": (fields.get("status") or {}).get("name", "Unknown"),
        "status_category": ((fields.get("status") or {}).get("statusCategory") or {}).get("name", ""),
        "assignee": (fields.get("assignee") or {}).get("displayName", "Unassigned"),
        "priority": (fields.get("priority") or {}).get("name", ""),
        "type": (fields.get("issuetype") or {}).get("name", ""),
        "updated": fields.get("updated", ""),
        "url": f"{browse_base}/browse/{issue.get('key', '')}",
    }
    if include_description:
        desc_raw = fields.get("description")
        if isinstance(desc_raw, dict):
            result["description"] = adf_to_text(desc_raw)
        else:
            result["description"] = str(desc_raw or "")
    return result


async def get_accessible_resources(token: str) -> list[dict]:
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(
            f"{_ATLASSIAN_API}/oauth/token/accessible-resources",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
        r.raise_for_status()
        return r.json()


async def get_site_url(token: str, cloud_id: str, user_id: str = "") -> str:
    """Return the Atlassian site URL for the given cloud_id, cached 1 hour."""
    cache_key = f"jira:site_url:{user_id or 'shared'}:{cloud_id}"
    cached = await cache_get(cache_key)
    if cached and isinstance(cached, str):
        return cached
    resources = await get_accessible_resources(token)
    for r in resources:
        if r.get("id") == cloud_id:
            url = r.get("url", "").rstrip("/")
            if url:
                await cache_set(cache_key, url, ttl=3600)
                return url
    return f"https://api.atlassian.com/ex/jira/{cloud_id}"


async def resolve_assignee(
    name: str, *, token: str = "", email: str = "", api_token: str = "",
    base_url: str = "", cloud_id: str = "",
) -> dict:
    """Search Jira's user directory and return provider-issued account identities.

    The legacy `account_id`, `current_user`, `ambiguous`, and `not_found` fields
    remain for existing callers. `items` is the additive structured contract used
    by the dynamic entity resolver.
    """
    name = str(name).strip()
    if not name:
        return {"not_found": True, "items": []}
    if name.lower() in ("me", "my"):
        url = f"{_base(base_url, cloud_id)}/myself"
        async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
            r = await c.get(url, headers=_headers(token, email, api_token))
            r.raise_for_status()
            user = r.json()
        account_id = str(user.get("accountId") or "")
        if not account_id:
            return {"current_user": True, "not_found": True, "items": []}
        row = {
            "accountId": account_id, "account_id": account_id,
            "displayName": user.get("displayName") or "Current user",
            "emailAddress": user.get("emailAddress"),
        }
        return {"current_user": True, "account_id": account_id, **row, "items": [row]}
    # Do not infer accountId from a broad character/length pattern. Atlassian
    # documents accountId as an opaque provider-issued value whose format can
    # vary; ordinary names such as "MalharBhatt" can look identifier-shaped.
    # Always resolve through Jira's directory so only a provider-returned ID is
    # used for assignment. The directory endpoint can also return a matching
    # identity when the caller supplies a known accountId as the query.
    url = f"{_base(base_url, cloud_id)}/user/search"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(url, headers=_headers(token, email, api_token),
                        params={"query": name, "maxResults": 10})
        r.raise_for_status()
        users = r.json()
    rows = [
        {
            "accountId": str(user.get("accountId") or ""),
            "account_id": str(user.get("accountId") or ""),
            "displayName": str(user.get("displayName") or ""),
            "emailAddress": user.get("emailAddress"),
            "active": user.get("active"),
            "accountType": user.get("accountType"),
        }
        for user in users if isinstance(user, dict) and user.get("accountId")
    ]
    if not rows:
        return {"not_found": True, "items": []}
    if len(rows) == 1:
        return {"account_id": rows[0]["accountId"], **rows[0], "items": rows}
    return {"ambiguous": True, "matches": rows, "items": rows}


async def list_projects_page(
    *, base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
    limit: int = 50, page_token: str = "",
) -> dict[str, Any]:
    limit = clamp_limit(limit, default=50, maximum=100)
    try:
        start_at = max(0, int(page_token or 0))
    except ValueError as exc:
        raise ValueError("Jira page_token must be a non-negative offset") from exc
    if str(start_at) != str(page_token or "0") and page_token:
        raise ValueError("Jira page_token must be a non-negative offset")
    url = f"{_base(base_url, cloud_id)}/project/search"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(url, headers=_headers(token, email), params={"startAt": start_at, "maxResults": limit})
        r.raise_for_status()
        payload = r.json()
    items = [
        {"key": p.get("key", ""), "name": p.get("name", ""), "type": p.get("projectTypeKey", "")}
        for p in payload.get("values", [])
    ]
    total = payload.get("total")
    next_offset = start_at + len(items)
    has_more = bool(payload.get("isLast") is False or (isinstance(total, int) and next_offset < total))
    return page_result(items, total_known=total if isinstance(total, int) else None,
                       next_page_token=str(next_offset) if has_more and items else None,
                       truncated=has_more)


async def list_projects(base_url: str = "", email: str = "", token: str = "", cloud_id: str = "") -> list[dict]:
    # Preserve legacy return shape for existing callers; the new page route uses list_projects_page.
    return (await list_projects_page(base_url=base_url, email=email, token=token, cloud_id=cloud_id))['items']


async def create_issue(
    project: str, summary: str, description: str = "", issue_type: str = "Task",
    base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> dict:
    project = str(project).strip()
    if not _PROJECT_KEY_RE.fullmatch(project):
        raise ValueError("Invalid Jira project key")
    if not summary.strip() or len(summary) > 255:
        raise ValueError("Jira issue summary must be 1–255 characters")
    url = f"{_base(base_url, cloud_id)}/issue"
    body: dict = {
        "fields": {
            "project": {"key": project},
            "summary": summary,
            "issuetype": {"name": issue_type if issue_type in ("Task", "Epic", "Subtask", "Story", "Bug") else "Task"},
        }
    }
    if description:
        body["fields"]["description"] = {
            "type": "doc", "version": 1,
            "content": [{"type": "paragraph", "content": [{"type": "text", "text": description}]}],
        }
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.post(url, headers=_headers(token, email), json=body)
        r.raise_for_status()
        data = r.json()
    browse_base = f"https://api.atlassian.com/ex/jira/{cloud_id}" if cloud_id else (base_url or settings.JIRA_BASE_URL).rstrip("/")
    return {"key": data["key"], "url": f"{browse_base}/browse/{data['key']}"}


def _adf_doc(text: str) -> dict:
    """Wrap plain text in a minimal Atlassian Document Format document (one paragraph per line)."""
    paragraphs = [
        {"type": "paragraph", "content": [{"type": "text", "text": line}]} if line else {"type": "paragraph"}
        for line in str(text).split("\n")
    ]
    return {"type": "doc", "version": 1, "content": paragraphs}


def _checked_issue_key(issue_key: str) -> str:
    key = str(issue_key or "").strip().upper()
    if not _ISSUE_KEY_RE.fullmatch(key):
        raise ValueError("Invalid Jira issue key")
    return key


async def update_issue(
    issue_key: str, summary: str | None = None, description: str | None = None,
    labels: list[str] | None = None, priority: str | None = None, assignee_account_id: str | None = None,
    base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> dict:
    """Edit fields of an issue (PUT /issue/{key}); only supplied fields change."""
    key = _checked_issue_key(issue_key)
    fields: dict = {}
    if summary is not None:
        if not summary.strip() or len(summary) > 255:
            raise ValueError("Jira issue summary must be 1–255 characters")
        fields["summary"] = summary
    if description is not None:
        fields["description"] = _adf_doc(description) if description.strip() else None
    if labels is not None:
        if any((not isinstance(x, str)) or not x.strip() or re.search(r"\s", x) for x in labels):
            raise ValueError("Jira labels must be non-empty and contain no spaces")
        fields["labels"] = list(labels)
    if priority is not None:
        fields["priority"] = {"name": priority}
    if assignee_account_id is not None:
        fields["assignee"] = {"accountId": assignee_account_id} if assignee_account_id else None
    if not fields:
        raise ValueError("No Jira fields to update")
    issue_url = f"{_base(base_url, cloud_id)}/issue/{key}"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.put(issue_url, headers=_headers(token, email), json={"fields": fields})
        r.raise_for_status()

        result: dict[str, Any] = {"key": key, "updated": sorted(fields)}
        # Jira's successful PUT response is commonly empty (204). It confirms
        # acceptance, not that the requested assignee is now visible on the
        # issue. Read the field back before reporting a reassignment as done.
        if assignee_account_id is not None:
            try:
                check = await c.get(
                    issue_url,
                    headers=_headers(token, email),
                    params={"fields": "assignee"},
                )
                check.raise_for_status()
                issue_fields = (check.json() or {}).get("fields") or {}
                assignee = issue_fields.get("assignee") or {}
                actual_account_id = str(assignee.get("accountId") or "")
                expected_account_id = str(assignee_account_id or "")
                verified = actual_account_id == expected_account_id if expected_account_id else not bool(assignee)
                result.update({
                    "assignee_verified": verified,
                    "assignee_account_id": actual_account_id or None,
                    "assignee_display_name": assignee.get("displayName"),
                })
                if not verified:
                    logger.warning(
                        "jira_assignee_write_not_verified issue=%s expected_present=%s actual_present=%s",
                        key, bool(expected_account_id), bool(actual_account_id),
                    )
            except Exception as exc:
                # The PUT may already have succeeded. A failed verification read
                # must be reported as uncertain, never as a failed write or success.
                result["assignee_verified"] = None
                result["assignee_verification_error"] = type(exc).__name__
                logger.warning(
                    "jira_assignee_verification_unavailable issue=%s error_type=%s",
                    key, type(exc).__name__,
                )
    return result


async def list_transitions(
    issue_key: str, base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> list[dict]:
    """Transitions currently available for an issue (id, name, target status)."""
    key = _checked_issue_key(issue_key)
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(f"{_base(base_url, cloud_id)}/issue/{key}/transitions", headers=_headers(token, email))
        r.raise_for_status()
        data = r.json()
    return [
        {"id": str(t.get("id") or ""), "name": t.get("name") or "", "to": ((t.get("to") or {}).get("name") or "")}
        for t in data.get("transitions", [])
    ]


async def transition_issue(
    issue_key: str, transition: str, comment: str = "",
    base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> dict:
    """Move an issue to another workflow status; ``transition`` is a transition id, name or target status."""
    key = _checked_issue_key(issue_key)
    wanted = str(transition or "").strip()
    if not wanted:
        raise ValueError("A transition id, name or target status is required")
    available = await list_transitions(key, base_url, email, token, cloud_id)
    folded = wanted.casefold()
    match = next((t for t in available if t["id"] == wanted), None) or next(
        (t for t in available if t["name"].casefold() == folded or t["to"].casefold() == folded), None
    )
    if match is None:
        raise LookupError("; ".join(f"{t['name']} -> {t['to']}" for t in available) or "no transitions available")
    body: dict = {"transition": {"id": match["id"]}}
    if comment.strip():
        body["update"] = {"comment": [{"add": {"body": _adf_doc(comment)}}]}
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.post(f"{_base(base_url, cloud_id)}/issue/{key}/transitions", headers=_headers(token, email), json=body)
        r.raise_for_status()
    return {"key": key, "transition": match["name"], "status": match["to"]}


async def add_comment(
    issue_key: str, body: str, base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> dict:
    key = _checked_issue_key(issue_key)
    if not str(body or "").strip():
        raise ValueError("Comment text is required")
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.post(f"{_base(base_url, cloud_id)}/issue/{key}/comment", headers=_headers(token, email), json={"body": _adf_doc(body)})
        r.raise_for_status()
        data = r.json()
    return {"key": key, "comment_id": str(data.get("id") or "")}


def _agile(cloud_id: str) -> str:
    return f"{_ATLASSIAN_API}/ex/jira/{cloud_id}/rest/agile/1.0"


async def resolve_sprint(ref: str, token: str = "", cloud_id: str = "", user_id: str = "") -> int:
    """Turn a sprint ID, exact name, or 'active' into one sprint ID. Never guesses."""
    text = str(ref or "").strip()
    if text.isdigit() and int(text) > 0:
        return int(text)
    wanted = text.casefold()
    current = wanted in {"active", "current", "active sprint", "current sprint", "open sprint"}
    matches: list[dict[str, Any]] = []
    for state in (["active"] if current else ["active", "future"]):
        page_token = ""
        while True:
            page = await list_sprints_page(state=state, limit=100, page_token=page_token,
                                           token=token, cloud_id=cloud_id, user_id=user_id)
            matches += [s for s in page["items"] if current or str(s["name"]).casefold() == wanted]
            page_token = page.get("next_page_token") or ""
            if not page_token:
                break
    if len(matches) == 1:
        return int(matches[0]["id"])
    if not matches:
        raise ValueError(f"No active or upcoming sprint matches '{text}'")
    choices = ", ".join(f"{s['name']} (ID {s['id']})" for s in matches[:10])
    raise ValueError(f"More than one sprint matches. Choose one: {choices}")


async def _agile_write(path: str, body: dict, token: str, cloud_id: str) -> dict:
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.post(f"{_agile(cloud_id)}{path}", headers=_headers(token), json=body)
        if r.status_code == 400:
            data = r.json()
            reasons = [*(data.get("errorMessages") or []), *(data.get("errors") or {}).values()]
            raise ValueError("Jira rejected the change: " + "; ".join(map(str, reasons))[:250])
        r.raise_for_status()
        return r.json() if r.content else {}


async def move_issue(issue_key: str, sprint: str = "", token: str = "", cloud_id: str = "", user_id: str = "") -> dict:
    """Move an issue into a sprint, or to the backlog when sprint is 'backlog'."""
    key = _checked_issue_key(issue_key)
    if str(sprint).strip().casefold() == "backlog":
        await _agile_write("/backlog/issue", {"issues": [key]}, token, cloud_id)
        return {"key": key, "destination": "the backlog"}
    sprint_id = await resolve_sprint(sprint, token, cloud_id, user_id)
    await _agile_write(f"/sprint/{sprint_id}/issue", {"issues": [key]}, token, cloud_id)
    return {"key": key, "destination": f"sprint {sprint_id}"}


async def save_sprint(fields: dict, token: str = "", cloud_id: str = "", user_id: str = "") -> dict:
    """Create a sprint (board_id given), or start, close or edit one (sprint given)."""
    body = {}
    for source, target in (("name", "name"), ("goal", "goal"), ("state", "state"),
                           ("start_date", "startDate"), ("end_date", "endDate")):
        value = str(fields.get(source) or "").strip()
        if value:
            if source in ("start_date", "end_date") and len(value) == 10:
                value += "T00:00:00.000Z"
            body[target] = value
    if fields.get("sprint"):
        if not body:
            raise ValueError("Say what to change on the sprint")
        sprint_id = await resolve_sprint(fields["sprint"], token, cloud_id, user_id)
        data = await _agile_write(f"/sprint/{sprint_id}", body, token, cloud_id)
    else:
        if not fields.get("board_id") or not body.get("name"):
            raise ValueError("A board ID and sprint name are required")
        data = await _agile_write("/sprint", {**body, "originBoardId": int(fields["board_id"])}, token, cloud_id)
    return {"id": data.get("id"), "name": data.get("name", ""), "state": data.get("state", "")}


async def delete_issue(
    issue_key: str, delete_subtasks: bool = False,
    base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
) -> dict:
    """Permanently delete an issue (requires the Delete Issues project permission)."""
    key = _checked_issue_key(issue_key)
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.delete(
            f"{_base(base_url, cloud_id)}/issue/{key}", headers=_headers(token, email),
            params={"deleteSubtasks": "true" if delete_subtasks else "false"},
        )
        r.raise_for_status()
    return {"key": key, "deleted": True}


async def list_issues_page(
    project: str = "", status: str = "", assignee: str = "", text: str = "",
    updated_after: str = "", updated_before: str = "", limit: int = 20,
    page_token: str = "", base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
    issue_type: str = "", unassigned: bool = False, status_category: str = "",
    count_only: bool = False, user_id: str = "",
) -> dict[str, Any]:
    limit = clamp_limit(limit, default=20, maximum=100)
    jql = build_jql(project=project, status=status, assignee=assignee, text=text,
                    updated_after=updated_after, updated_before=updated_before,
                    issue_type=issue_type, unassigned=unassigned, status_category=status_category)
    url = f"{_base(base_url, cloud_id)}/search/jql"
    if count_only:
        count_url = f"{_base(base_url, cloud_id)}/issue/count"
        try:
            async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
                r = await c.post(count_url, headers=_headers(token, email), json={"jql": jql})
                r.raise_for_status()
                payload = r.json()
            count = payload.get("count")
            if not isinstance(count, int):
                return {"count": None, "approximate": True, "jql": jql}
            return {"count": count, "approximate": True, "jql": jql}
        except Exception:
            return {"count": None, "approximate": True, "jql": jql}
    params = {"jql": jql, "maxResults": limit,
              "fields": "summary,status,assignee,priority,issuetype,updated"}
    if page_token:
        if len(page_token) > 1024 or any(ord(c) < 32 for c in page_token):
            raise ValueError("Invalid Jira page_token")
        params["nextPageToken"] = page_token
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(url, headers=_headers(token, email), params=params)
        r.raise_for_status()
        payload = r.json()
    # Build browse_base from site URL for OAuth users
    if cloud_id and token:
        try:
            site_url = await get_site_url(token, cloud_id, user_id)
            browse_base = site_url
        except Exception:
            browse_base = f"https://api.atlassian.com/ex/jira/{cloud_id}"
    elif cloud_id:
        browse_base = f"https://api.atlassian.com/ex/jira/{cloud_id}"
    else:
        browse_base = (base_url or settings.JIRA_BASE_URL).rstrip("/")
    items = [_issue_view(issue, browse_base, include_description=False) for issue in payload.get("issues", [])]
    next_token = payload.get("nextPageToken") or None
    total = payload.get("total")
    return page_result(items, total_known=total if isinstance(total, int) else None,
                       next_page_token=next_token, truncated=bool(next_token))


async def list_sprints_page(
    state: str = "active",
    project: str = "",
    limit: int = 50,
    start_at: int = 0,
    page_token: str = "",
    token: str = "",
    cloud_id: str = "",
    user_id: str = "",
) -> dict[str, Any]:
    """List sprints across boards with a stable, opaque continuation cursor."""
    limit = clamp_limit(limit, default=50, maximum=100)
    state = state.strip().lower() if state.strip().lower() in ("active", "closed", "future") else "active"
    boards_url = f"{_ATLASSIAN_API}/ex/jira/{cloud_id}/rest/agile/1.0/board"
    board_params: dict[str, Any] = {"maxResults": 50}
    if project:
        project = project.strip().upper()
        board_params["projectKeyOrId"] = project

    cursor: dict[str, Any] = {}
    if page_token:
        cursor = decode_cursor(page_token)
        if (
            cursor.get("version") != 1
            or cursor.get("state") != state
            or cursor.get("project", "") != project
        ):
            raise ValueError("Jira sprint page_token does not match this state/project query")
    board_index = cursor.get("board_index", 0) if cursor else 0
    sprint_start_at = cursor.get("start_at", 0) if cursor else start_at
    if (
        isinstance(board_index, bool) or not isinstance(board_index, int)
        or board_index < 0 or board_index > 10000
        or isinstance(sprint_start_at, bool) or not isinstance(sprint_start_at, int)
        or sprint_start_at < 0 or sprint_start_at > 100000
    ):
        raise ValueError("Jira sprint page_token is invalid")

    # Load all accessible boards. Jira's Agile endpoint paginates the board
    # collection independently from each board's sprint collection.
    boards: list[dict[str, Any]] = []
    board_start_at = 0
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        while True:
            r = await c.get(
                boards_url,
                headers=_headers(token),
                params={**board_params, "startAt": board_start_at},
            )
            r.raise_for_status()
            boards_payload = r.json()
            board_values = boards_payload.get("values", []) or []
            boards.extend(board for board in board_values if isinstance(board, dict))
            next_board_start = board_start_at + len(board_values)
            total_boards = boards_payload.get("total")
            is_last_board_page = boards_payload.get("isLast")
            if (
                not board_values
                or is_last_board_page is True
                or (isinstance(total_boards, int) and next_board_start >= total_boards)
                or (is_last_board_page is None and len(board_values) < 50)
                or next_board_start <= board_start_at
            ):
                break
            board_start_at = next_board_start

    if not boards:
        return page_result(
            [], total_known=0, next_page_token=None, truncated=False,
            limits_applied={"page_size": limit, "boards_scanned": 0},
        )

    if board_index > len(boards):
        raise ValueError("Jira sprint page_token refers to an unavailable board page")

    # Each cursor points to one board and that board's Jira startAt offset.
    # This allows the caller to continue without conflating offsets across boards.
    sprints: list[dict[str, Any]] = []
    seen: set[int] = set()
    next_cursor: str | None = None
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        while board_index < len(boards) and len(sprints) < limit:
            board = boards[board_index]
            board_id = board.get("id")
            if not board_id:
                board_index += 1
                sprint_start_at = 0
                continue
            sprint_url = f"{_ATLASSIAN_API}/ex/jira/{cloud_id}/rest/agile/1.0/board/{board_id}/sprint"
            try:
                request_limit = min(100, limit - len(sprints))
                sr = await c.get(sprint_url, headers=_headers(token),
                                 params={
                                     "state": state,
                                     "maxResults": request_limit,
                                     "startAt": sprint_start_at,
                                 })
                sr.raise_for_status()
                sprint_payload = sr.json()
                sprint_values = sprint_payload.get("values", []) or []
                for s in sprint_values:
                    sid = s.get("id")
                    if sid and sid not in seen:
                        seen.add(sid)
                        sprints.append({
                            "id":           sid,
                            "name":         s.get("name", ""),
                            "state":        s.get("state", ""),
                            "board":        board.get("name", ""),
                            "start_date":   (s.get("startDate") or "")[:10],
                            "end_date":     (s.get("endDate") or "")[:10],
                            "goal":         s.get("goal", ""),
                        })

                next_sprint_start = sprint_start_at + len(sprint_values)
                total_sprints = sprint_payload.get("total")
                is_last_sprint_page = sprint_payload.get("isLast")
                if is_last_sprint_page is None:
                    is_last_sprint_page = (
                        next_sprint_start >= total_sprints
                        if isinstance(total_sprints, int)
                        else len(sprint_values) < request_limit
                    )
                if not sprint_values:
                    is_last_sprint_page = True

                if is_last_sprint_page:
                    board_index += 1
                    sprint_start_at = 0
                else:
                    sprint_start_at = next_sprint_start
                    if len(sprints) >= limit:
                        next_cursor = encode_cursor({
                            "version": 1,
                            "state": state,
                            "project": project,
                            "board_index": board_index,
                            "start_at": sprint_start_at,
                        })
                        break
            except httpx.HTTPStatusError as exc:
                # 404 = board has no sprint support (Kanban); skip silently
                if exc.response.status_code != 404:
                    raise
                board_index += 1
                sprint_start_at = 0

    if next_cursor is None and board_index < len(boards):
        next_cursor = encode_cursor({
            "version": 1,
            "state": state,
            "project": project,
            "board_index": board_index,
            "start_at": sprint_start_at,
        })

    return page_result(
        sprints,
        total_known=None,
        next_page_token=next_cursor,
        truncated=bool(next_cursor),
        limits_applied={"page_size": limit, "boards_scanned": len(boards)},
    )


async def list_sprint_issues_page(
    sprint_id: int | str, *, limit: int = 50, page_token: str = "",
    token: str = "", cloud_id: str = "", user_id: str = "",
) -> dict[str, Any]:
    """List issues in a sprint using Jira's existing paged JQL search contract."""
    try:
        sprint_number = int(sprint_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("Jira sprint_id must be a positive integer") from exc
    if sprint_number < 1:
        raise ValueError("Jira sprint_id must be a positive integer")
    limit = clamp_limit(limit, default=50, maximum=100)
    if page_token and (len(page_token) > 8192 or any(ord(ch) < 32 for ch in page_token)):
        raise ValueError("Invalid Jira sprint issues page_token")
    jql = f"sprint = {sprint_number} ORDER BY key ASC"
    params: dict[str, Any] = {
        "jql": jql, "maxResults": limit,
        "fields": "summary,status,assignee,priority,issuetype,updated,parent",
    }
    if page_token:
        params["nextPageToken"] = page_token
    url = f"{_base(cloud_id=cloud_id)}/search/jql"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
        response = await client.get(url, headers=_headers(token), params=params)
        response.raise_for_status()
        payload = response.json()
    try:
        browse_base = await get_site_url(token, cloud_id, user_id) if cloud_id and token else ""
        if browse_base.startswith(f"{_ATLASSIAN_API}/ex/jira/"):
            browse_base = ""
    except Exception:
        browse_base = ""
    raw_issues = payload.get("issues", []) or []
    items = [_issue_view(issue, browse_base, include_description=False) for issue in raw_issues]
    if not browse_base:
        for item in items:
            item["url"] = ""
    total = payload.get("total")
    next_token = payload.get("nextPageToken") or None
    return page_result(
        items, total_known=total if isinstance(total, int) else None,
        next_page_token=next_token, truncated=bool(next_token),
        limits_applied={"page_size": limit}, content_trust="untrusted",
    )


async def get_issue_changelog_page(
    issue_key: str, *, limit: int = 50, page_token: str = "",
    token: str = "", cloud_id: str = "",
) -> dict[str, Any]:
    """Return paged Jira issue changelog history."""
    issue_key = str(issue_key).strip().upper()
    if not _ISSUE_KEY_RE.fullmatch(issue_key):
        raise ValueError("Invalid Jira issue key")
    limit = clamp_limit(limit, default=50, maximum=100)
    cursor = decode_cursor(page_token) if page_token else {}
    if cursor and (cursor.get("version") != 1 or cursor.get("issue_key") != issue_key):
        raise ValueError("Jira changelog page_token does not match this issue")
    start_at = cursor.get("start_at", 0) if cursor else 0
    if isinstance(start_at, bool) or not isinstance(start_at, int) or not 0 <= start_at <= 1_000_000:
        raise ValueError("Jira changelog page_token is invalid")
    url = f"{_base(cloud_id=cloud_id)}/issue/{issue_key}/changelog"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
        response = await client.get(url, headers=_headers(token), params={"startAt": start_at, "maxResults": limit})
        response.raise_for_status()
        payload = response.json()
    histories = payload.get("values", []) or []
    items: list[dict[str, Any]] = []
    for history in histories:
        author = history.get("author") or {}
        changes = []
        for change in history.get("items", []) or []:
            changes.append({
                "field": change.get("field", ""),
                "from": change.get("fromString") or change.get("from"),
                "to": change.get("toString") or change.get("to"),
            })
        items.append({
            "id": history.get("id", ""),
            "created": history.get("created", ""),
            "author": author.get("displayName", "Unknown"),
            "changes": changes,
        })
    total = payload.get("total")
    next_start = start_at + len(histories)
    if isinstance(total, int):
        has_more = next_start < total
    elif isinstance(payload.get("isLast"), bool):
        has_more = not payload["isLast"]
    else:
        has_more = len(histories) >= limit
    next_token = encode_cursor({"version": 1, "issue_key": issue_key, "start_at": next_start}) if has_more else None
    return page_result(items, total_known=total if isinstance(total, int) else None,
                       next_page_token=next_token, truncated=bool(next_token),
                       limits_applied={"page_size": limit, "start_at": start_at}, content_trust="untrusted")


async def get_issue_links_page(
    issue_key: str, *, limit: int = 50, page_token: str = "",
    token: str = "", cloud_id: str = "", user_id: str = "",
) -> dict[str, Any]:
    """Read issue links and subtasks, then paginate the complete returned set."""
    issue_key = str(issue_key).strip().upper()
    if not _ISSUE_KEY_RE.fullmatch(issue_key):
        raise ValueError("Invalid Jira issue key")
    limit = clamp_limit(limit, default=50, maximum=100)
    cursor = decode_cursor(page_token) if page_token else {}
    if cursor and (cursor.get("version") != 1 or cursor.get("issue_key") != issue_key):
        raise ValueError("Jira issue-links page_token does not match this issue")
    offset = cursor.get("offset", 0) if cursor else 0
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= 10000:
        raise ValueError("Jira issue-links page_token is invalid")
    url = f"{_base(cloud_id=cloud_id)}/issue/{issue_key}"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
        response = await client.get(url, headers=_headers(token), params={"fields": "summary,issuelinks,subtasks"})
        response.raise_for_status()
        payload = response.json()
    fields = payload.get("fields", {}) or {}
    try:
        browse_base = await get_site_url(token, cloud_id, user_id) if cloud_id and token else ""
        if browse_base.startswith(f"{_ATLASSIAN_API}/ex/jira/"):
            browse_base = ""
    except Exception:
        browse_base = ""
    items: list[dict[str, Any]] = []
    for link in fields.get("issuelinks", []) or []:
        link_type = link.get("type") or {}
        direction = "outward" if link.get("outwardIssue") else "inward"
        linked = link.get("outwardIssue") or link.get("inwardIssue") or {}
        linked_fields = linked.get("fields") or {}
        linked_status = (linked_fields.get("status") or {}).get("name", "Unknown")
        items.append({
            "kind": "issue_link", "direction": direction,
            "link_type": link_type.get("name", ""),
            "description": link_type.get("outward" if direction == "outward" else "inward", ""),
            "key": linked.get("key", ""), "summary": linked_fields.get("summary", ""),
            "status": linked_status,
            "url": f"{browse_base}/browse/{linked.get('key', '')}" if browse_base and linked.get("key") else "",
        })
    for subtask in fields.get("subtasks", []) or []:
        sub_fields = subtask.get("fields") or {}
        items.append({
            "kind": "subtask", "key": subtask.get("key", ""),
            "summary": sub_fields.get("summary", ""),
            "status": (sub_fields.get("status") or {}).get("name", "Unknown"),
            "url": f"{browse_base}/browse/{subtask.get('key', '')}" if browse_base and subtask.get("key") else "",
        })
    total = len(items)
    selected = items[offset:offset + limit]
    next_offset = offset + len(selected)
    next_token = encode_cursor({"version": 1, "issue_key": issue_key, "offset": next_offset}) if next_offset < total else None
    return page_result(selected, total_known=total, next_page_token=next_token, truncated=bool(next_token),
                       limits_applied={"page_size": limit, "offset": offset}, issue_key=issue_key,
                       content_trust="untrusted")


async def list_epic_children_page(
    epic_key: str, *, limit: int = 50, page_token: str = "",
    token: str = "", cloud_id: str = "", user_id: str = "",
) -> dict[str, Any]:
    """Find issues whose Jira parent is the supplied epic."""
    epic_key = str(epic_key).strip().upper()
    if not _ISSUE_KEY_RE.fullmatch(epic_key):
        raise ValueError("Invalid Jira epic key")
    limit = clamp_limit(limit, default=50, maximum=100)
    jql = f"parent = {_jql_string(epic_key, 'epic key', max_length=100)} ORDER BY key ASC"
    params: dict[str, Any] = {"jql": jql, "maxResults": limit,
                              "fields": "summary,status,assignee,priority,issuetype,updated,parent"}
    if page_token:
        if len(page_token) > 8192 or any(ord(ch) < 32 for ch in page_token):
            raise ValueError("Invalid Jira epic children page_token")
        params["nextPageToken"] = page_token
    url = f"{_base(cloud_id=cloud_id)}/search/jql"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
        response = await client.get(url, headers=_headers(token), params=params)
        response.raise_for_status()
        payload = response.json()
    try:
        browse_base = await get_site_url(token, cloud_id, user_id) if cloud_id and token else ""
        if browse_base.startswith(f"{_ATLASSIAN_API}/ex/jira/"):
            browse_base = ""
    except Exception:
        browse_base = ""
    raw_issues = payload.get("issues", []) or []
    items = [_issue_view(issue, browse_base, include_description=False) for issue in raw_issues]
    if not browse_base:
        for item in items:
            item["url"] = ""
    next_token = payload.get("nextPageToken") or None
    total = payload.get("total")
    return page_result(items, total_known=total if isinstance(total, int) else None,
                       next_page_token=next_token, truncated=bool(next_token),
                       limits_applied={"page_size": limit}, epic_key=epic_key, content_trust="untrusted")


async def list_boards_page(
    *, project: str = "", limit: int = 50, page_token: str = "",
    token: str = "", cloud_id: str = "",
) -> dict[str, Any]:
    """List accessible Jira Agile boards with offset pagination."""
    limit = clamp_limit(limit, default=50, maximum=100)
    params: dict[str, Any] = {"maxResults": limit}
    if project:
        project = str(project).strip()
        if not (_PROJECT_KEY_RE.fullmatch(project) or project.isdigit()):
            raise ValueError("Invalid Jira project key or ID")
        params["projectKeyOrId"] = project
    cursor = decode_cursor(page_token) if page_token else {}
    if cursor and (cursor.get("version") != 1 or cursor.get("project", "") != project):
        raise ValueError("Jira boards page_token does not match this project filter")
    start_at = cursor.get("start_at", 0) if cursor else 0
    if isinstance(start_at, bool) or not isinstance(start_at, int) or not 0 <= start_at <= 1_000_000:
        raise ValueError("Jira boards page_token is invalid")
    params["startAt"] = start_at
    url = f"{_ATLASSIAN_API}/ex/jira/{cloud_id}/rest/agile/1.0/board"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
        response = await client.get(url, headers=_headers(token), params=params)
        response.raise_for_status()
        payload = response.json()
    boards = payload.get("values", []) or []
    total = payload.get("total")
    next_start = start_at + len(boards)
    if isinstance(total, int):
        has_more = next_start < total
    elif isinstance(payload.get("isLast"), bool):
        has_more = not payload["isLast"]
    else:
        has_more = len(boards) >= limit
    next_token = encode_cursor({"version": 1, "project": project, "start_at": next_start}) if has_more else None
    items = [{
        "id": board.get("id"), "name": board.get("name", ""),
        "type": board.get("type", ""), "location": board.get("location", {}),
        "self": board.get("self", ""),
    } for board in boards]
    return page_result(items, total_known=total if isinstance(total, int) else None,
                       next_page_token=next_token, truncated=bool(next_token),
                       limits_applied={"page_size": limit, "start_at": start_at}, content_trust="untrusted")


async def list_issues(
    project: str, status: str = "", base_url: str = "", email: str = "", token: str = "", cloud_id: str = "",
    *, assignee: str = "", text: str = "", updated_after: str = "", updated_before: str = "", limit: int = 20,
) -> list[dict]:
    """Legacy list return shape; accepts additive filter arguments."""
    result = await list_issues_page(project, status, assignee, text, updated_after, updated_before,
                                    limit, "", base_url, email, token, cloud_id)
    return result["items"]


async def get_issue(issue_key: str, base_url: str = "", email: str = "", token: str = "",
                    cloud_id: str = "", user_id: str = "") -> dict:
    issue_key = str(issue_key).strip().upper()
    if not _ISSUE_KEY_RE.fullmatch(issue_key):
        raise ValueError("Invalid Jira issue key")
    url = f"{_base(base_url, cloud_id)}/issue/{issue_key}"
    async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as c:
        r = await c.get(url, headers=_headers(token, email),
                        params={"fields": "summary,status,assignee,priority,issuetype,updated,description,comment"})
        r.raise_for_status()
        data = r.json()
    if cloud_id and token:
        try:
            site_url = await get_site_url(token, cloud_id, user_id)
            browse_base = site_url
        except Exception:
            browse_base = f"https://api.atlassian.com/ex/jira/{cloud_id}"
    elif cloud_id:
        browse_base = f"https://api.atlassian.com/ex/jira/{cloud_id}"
    else:
        browse_base = (base_url or settings.JIRA_BASE_URL).rstrip("/")
    viewed = _issue_view(data, browse_base)
    # Comments: convert ADF bodies to plain text
    comments_raw = ((data.get("fields") or {}).get("comment") or {}).get("comments") or []
    comments = []
    for c in comments_raw:
        body_raw = c.get("body")
        body_text = adf_to_text(body_raw) if isinstance(body_raw, dict) else str(body_raw or "")
        comments.append({
            "author": (c.get("author") or {}).get("displayName", ""),
            "body": body_text,
            "created": c.get("created", ""),
        })
    viewed["comments"] = comments
    return viewed
