"""Google Calendar API v3 client with complete pagination metadata."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from sharedlib.http_client import GOOGLE_CAL_CLIENT, pooled_request_client
from package.app.models.pagination import google_page
from package.app.models.provider_capabilities import clamp_limit, page_result

_GCAL_API = "https://www.googleapis.com/calendar/v3"


async def _get_headers(access_token: str) -> dict:
    return {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}


def _aware_bound(value: str, label: str) -> str:
    """Legacy strict form — kept for callers that already have tz-aware strings."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO datetime") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_time_bound(value: str, label: str, tz_name: str, *, end_of_day: bool = False) -> str:
    """Accept date-only, naive datetime, or tz-aware datetime.

    - Date-only (YYYY-MM-DD): interpreted as midnight in *tz_name*.
      If *end_of_day* is True (Google timeMax), use the next local midnight as
      the exclusive upper bound so the entire requested date is included.
    - Naive datetime: interpreted in *tz_name*.
    - Tz-aware datetime: used as-is.
    - If *tz_name* is empty and the value is naive/date-only, raises ValueError
      asking the user to set their timezone.
    """
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    value = str(value).strip()
    # Date-only: YYYY-MM-DD
    if len(value) == 10 and value[4] == "-" and value[7] == "-":
        if not tz_name:
            raise ValueError(
                f"{label} is a date without a timezone. "
                "Please set your timezone in your profile so I can interpret it correctly."
            )
        try:
            zone = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone '{tz_name}'") from exc
        from datetime import date as _date, time as _time
        d = _date.fromisoformat(value)
        boundary_date = d + timedelta(days=1) if end_of_day else d
        naive = datetime.combine(boundary_date, _time(0, 0, 0))
        aware = naive.replace(tzinfo=zone)
        return aware.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    # Datetime string
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be YYYY-MM-DD or an ISO datetime") from exc
    if parsed.tzinfo is None:
        if not tz_name:
            raise ValueError(
                f"{label} has no timezone offset. "
                "Please set your timezone in your profile so I can interpret it correctly."
            )
        try:
            zone = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone '{tz_name}'") from exc
        parsed = parsed.replace(tzinfo=zone)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _localize_calendar_wall_time(value: datetime, zone: ZoneInfo, field: str) -> datetime:
    """Resolve a naive local wall time without silently guessing across DST changes."""
    candidates: list[datetime] = []
    for fold in (0, 1):
        candidate = value.replace(tzinfo=zone, fold=fold)
        round_trip = candidate.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None)
        if round_trip == value:
            candidates.append(candidate)
    if not candidates:
        raise ValueError(
            f"Calendar {field}.dateTime falls in a daylight-saving time gap for {zone.key}. "
            "Choose a valid local time or provide an explicit UTC offset."
        )
    if len(candidates) == 2 and candidates[0].utcoffset() != candidates[1].utcoffset():
        raise ValueError(
            f"Calendar {field}.dateTime is ambiguous in {zone.key} because clocks change. "
            "Provide an explicit UTC offset to identify the intended time."
        )
    return candidates[0]


def normalize_event_times(body: dict, timezone_name: str = "", *, require_both: bool = True) -> dict:
    """Normalize Google Calendar event dates using RFC3339 offsets and IANA zones.

    All-day ``date`` values remain date-only. Timed values that already carry an
    offset are preserved. Naive timed values must identify an IANA zone either in
    the event value or in ``timezone_name``; DST gaps/overlaps are rejected rather
    than silently scheduling at a different instant.
    """
    if not isinstance(body, dict):
        raise ValueError("Calendar event must be a JSON object")
    normalized = dict(body)
    parsed_times: dict[str, datetime] = {}
    value_kinds: set[str] = set()
    for field in ("start", "end"):
        value = normalized.get(field)
        if value is None and not require_both:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"Calendar event requires a valid {field} value")
        item = dict(value)
        raw_datetime = item.get("dateTime")
        raw_date = item.get("date")
        if raw_datetime and raw_date:
            raise ValueError(f"Calendar {field} must contain either dateTime or date, not both")
        if raw_date:
            from datetime import date as _date
            try:
                _date.fromisoformat(str(raw_date))
            except ValueError as exc:
                raise ValueError(f"Calendar {field}.date must be YYYY-MM-DD") from exc
            value_kinds.add("date")
        elif raw_datetime:
            try:
                parsed = datetime.fromisoformat(str(raw_datetime).strip().replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"Calendar {field}.dateTime must be an ISO datetime") from exc
            event_zone_name = str(item.get("timeZone") or timezone_name or "").strip()
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                if not event_zone_name:
                    raise ValueError(
                        f"Calendar {field}.dateTime has no timezone. Provide the user's IANA timezone "
                        "or an explicit UTC offset."
                    )
                try:
                    zone = ZoneInfo(event_zone_name)
                except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
                    raise ValueError(f"Unknown IANA timezone '{event_zone_name}' for Calendar {field}") from exc
                parsed = _localize_calendar_wall_time(parsed, zone, field)
                item["timeZone"] = zone.key
            elif event_zone_name:
                try:
                    item["timeZone"] = ZoneInfo(event_zone_name).key
                except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
                    raise ValueError(f"Unknown IANA timezone '{event_zone_name}' for Calendar {field}") from exc
            item["dateTime"] = parsed.isoformat()
            parsed_times[field] = parsed
            value_kinds.add("dateTime")
        else:
            raise ValueError(f"Calendar {field} must contain a date or dateTime")
        normalized[field] = item

    if require_both and ("start" not in normalized or "end" not in normalized):
        raise ValueError("Calendar event requires start and end values")
    if len(value_kinds) > 1:
        raise ValueError("Calendar event start and end must both be all-day dates or timed datetimes")
    if parsed_times.get("start") and parsed_times.get("end"):
        if parsed_times["end"].astimezone(timezone.utc) <= parsed_times["start"].astimezone(timezone.utc):
            raise ValueError("Calendar event end must be later than its start")
    return normalized


async def list_events_page(
    access_token: str, max_results: int = 10, time_min: str | None = None,
    time_max: str | None = None, order_by: str = "startTime", single_events: bool = True,
    page_token: str = "", user_timezone: str = "", calendar_id: str = "primary",
    q: str = "", count_only: bool = False,
) -> dict[str, Any]:
    limit = clamp_limit(max_results, default=10, maximum=2500)
    calendar = str(calendar_id or "primary").strip()
    if not calendar or len(calendar) > 1024 or any(ord(ch) < 32 for ch in calendar):
        raise ValueError("Invalid Google Calendar calendar_id")
    query = str(q or "").strip()
    if len(query) > 500 or any(ord(ch) < 32 for ch in query):
        raise ValueError("Google Calendar q must be at most 500 characters without control characters")
    now_utc = datetime.now(timezone.utc)
    if time_min:
        start = normalize_time_bound(time_min, "time_min", user_timezone)
    elif time_max:
        # Only default to now when time_max is in the future; for past-only
        # queries (e.g. "meetings before yesterday") omit timeMin entirely.
        candidate_end = normalize_time_bound(time_max, "time_max", user_timezone, end_of_day=True)
        candidate_end_dt = datetime.fromisoformat(candidate_end.replace("Z", "+00:00"))
        start = now_utc.isoformat().replace("+00:00", "Z") if candidate_end_dt > now_utc else ""
    else:
        start = now_utc.isoformat().replace("+00:00", "Z")
    end = normalize_time_bound(time_max, "time_max", user_timezone, end_of_day=True) if time_max else ""
    if start and end and start >= end:
        raise ValueError("time_min must be earlier than time_max")
    if count_only:
        # Events.list does not expose a portable aggregate count. Traverse a
        # bounded number of pages and never label a capped count as exact.
        # Use the largest efficient page size regardless of the caller's max_results
        # so that a 250-event month is not artificially capped.
        count_page_size = 250
        count = 0
        cursor = ""
        pages_scanned = 0
        scan_page_cap = 100
        while pages_scanned < scan_page_cap:
            page = await list_events_page(
                access_token, max_results=count_page_size, time_min=start, time_max=end,
                order_by=order_by, single_events=single_events, page_token=cursor,
                user_timezone="", calendar_id=calendar, q=query, count_only=False,
            )
            count += len(page.get("items") or [])
            pages_scanned += 1
            cursor = str(page.get("next_page_token") or "")
            if not cursor:
                break
        complete = not bool(cursor)
        return page_result(
            [], total_known=count if complete else None, next_page_token=None,
            truncated=not complete, count=count, count_complete=complete, count_only=True,
            limits_applied={"page_size": count_page_size, "max_pages": scan_page_cap, "pages_scanned": pages_scanned},
            completeness_note=(
                f"Exact count across the completed calendar query: {count} event(s)."
                if complete else
                f"At least {count} event(s) matched; the calendar count scan reached {scan_page_cap} pages. "
                "The full matching total is larger or unknown."
            ),
        )
    params: dict[str, Any] = {"maxResults": limit, "orderBy": order_by,
                              "singleEvents": str(single_events).lower()}
    if start:
        params["timeMin"] = start
    if end:
        params["timeMax"] = end
    if query:
        params["q"] = query
    if page_token:
        if len(page_token) > 4096 or any(ord(ch) < 32 for ch in page_token):
            raise ValueError("Invalid Google Calendar page_token")
        params["pageToken"] = page_token
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=15.0) as client:
        response = await client.get(
            f"{_GCAL_API}/calendars/{quote(calendar, safe='')}/events",
            headers=await _get_headers(access_token), params=params,
        )
        response.raise_for_status()
        payload = response.json()
    result = google_page(payload, "items", total_known=payload.get("totalItems") if isinstance(payload.get("totalItems"), int) else None)
    result["limits_applied"] = {"max_results": limit}
    return result


async def list_events(
    access_token: str, max_results: int = 10, time_min: str | None = None,
    time_max: str | None = None, order_by: str = "startTime", single_events: bool = True,
    calendar_id: str = "primary", q: str = "", count_only: bool = False,
) -> list[dict]:
    return (await list_events_page(
        access_token, max_results, time_min, time_max, order_by, single_events,
        calendar_id=calendar_id, q=q, count_only=count_only,
    ))["items"]


async def create_event(body: dict, access_token: str, timezone_name: str = "") -> dict:
    event_body = normalize_event_times(body, timezone_name) if any(
        isinstance(body.get(field), dict) and body[field].get("dateTime") for field in ("start", "end")
    ) else body
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.post(f"{_GCAL_API}/calendars/primary/events",
                                     headers=await _get_headers(access_token), json=event_body)
        response.raise_for_status()
        return response.json()


async def get_event(event_id: str, access_token: str, calendar_id: str = "primary") -> dict:
    event = str(event_id or "").strip()
    calendar = str(calendar_id or "primary").strip()
    if not event or len(event) > 1024 or any(ord(ch) < 32 for ch in event):
        raise ValueError("Invalid Google Calendar event_id")
    if not calendar or len(calendar) > 1024 or any(ord(ch) < 32 for ch in calendar):
        raise ValueError("Invalid Google Calendar calendar_id")
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.get(
            f"{_GCAL_API}/calendars/{quote(calendar, safe='')}/events/{quote(event, safe='')}",
            headers=await _get_headers(access_token),
        )
        response.raise_for_status()
        return response.json()


async def update_event(event_id: str, body: dict, access_token: str) -> dict:
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.put(f"{_GCAL_API}/calendars/primary/events/{event_id}",
                                    headers=await _get_headers(access_token), json=body)
        response.raise_for_status()
        return response.json()


async def patch_event(
    event_id: str, body: dict, access_token: str, calendar_id: str = "primary", timezone_name: str = "",
) -> dict:
    """Partially update an event (events.patch): only the supplied fields change."""
    event = str(event_id or "").strip()
    calendar = str(calendar_id or "primary").strip()
    if not event or len(event) > 1024 or any(ord(ch) < 32 for ch in event):
        raise ValueError("Invalid Google Calendar event_id")
    if not calendar or len(calendar) > 1024 or any(ord(ch) < 32 for ch in calendar):
        raise ValueError("Invalid Google Calendar calendar_id")
    patch = dict(body)
    if any(isinstance(patch.get(f), dict) and (patch[f].get("dateTime") or patch[f].get("date")) for f in ("start", "end")):
        time_fields = {field: patch[field] for field in ("start", "end") if field in patch}
        normalized_times = normalize_event_times(time_fields, timezone_name, require_both=False)
        patch.update(normalized_times)
    if not patch:
        raise ValueError("No event fields to update")
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.patch(
            f"{_GCAL_API}/calendars/{quote(calendar, safe='')}/events/{quote(event, safe='')}",
            headers=await _get_headers(access_token), json=patch,
        )
        response.raise_for_status()
        return response.json()


async def delete_event(event_id: str, access_token: str, calendar_id: str = "primary") -> dict:
    event = str(event_id or "").strip()
    calendar = str(calendar_id or "primary").strip()
    if not event or len(event) > 1024 or any(ord(ch) < 32 for ch in event):
        raise ValueError("Invalid Google Calendar event_id")
    if not calendar or len(calendar) > 1024 or any(ord(ch) < 32 for ch in calendar):
        raise ValueError("Invalid Google Calendar calendar_id")
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.delete(
            f"{_GCAL_API}/calendars/{quote(calendar, safe='')}/events/{quote(event, safe='')}",
            headers=await _get_headers(access_token),
        )
        response.raise_for_status()
        return {"deleted": event, "calendar_id": calendar}


async def list_calendars_page(
    access_token: str, max_results: int = 100, page_token: str = "",
) -> dict[str, Any]:
    limit = clamp_limit(max_results, default=100, maximum=250)
    params: dict[str, Any] = {"maxResults": limit}
    if page_token:
        if len(page_token) > 4096 or any(ord(ch) < 32 for ch in page_token):
            raise ValueError("Invalid Google Calendar page_token")
        params["pageToken"] = page_token
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as client:
        response = await client.get(
            f"{_GCAL_API}/users/me/calendarList",
            headers=await _get_headers(access_token), params=params,
        )
        response.raise_for_status()
        payload = response.json()
    result = google_page(payload, "items")
    result["limits_applied"] = {"max_results": limit}
    return result


async def list_calendars(access_token: str) -> list[dict]:
    """Compatibility list helper; follows provider pages with a finite safety bound."""
    items: list[dict] = []
    page_token = ""
    for _ in range(10):
        page = await list_calendars_page(access_token, max_results=250, page_token=page_token)
        items.extend(page.get("items", []))
        page_token = str(page.get("next_page_token") or "")
        if not page_token:
            break
    return items
