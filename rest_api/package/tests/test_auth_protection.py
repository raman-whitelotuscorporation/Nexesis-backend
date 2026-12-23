from unittest.mock import AsyncMock, patch

import pytest

from package.app.auth import protection


@pytest.fixture(autouse=True)
def redis_down():
    """Exercise the in-memory fallback: protection must hold without Redis."""
    protection._memory.clear()
    with patch.object(protection, "get_redis", side_effect=ConnectionError), \
         patch.object(protection.settings, "TURNSTILE_SECRET_KEY", ""):
        yield


def _backend(code):
    return AsyncMock(return_value={"code": code, "response": {}})


async def _login(client, ip, email="a@example.com"):
    return await client.post(
        "/api/auth/login",
        json={"email": email, "password": "wrong"},
        headers={"X-Real-IP": ip},
    )


@pytest.mark.asyncio
async def test_lockout_after_five_failures_from_one_ip(client):
    backend = _backend(401)
    with patch("package.app.api.auth.acall_service", backend):
        codes = [(await _login(client, "1.1.1.1")).status_code for _ in range(7)]
    assert codes == [401] * 5 + [429] * 2
    assert backend.await_count == 5


@pytest.mark.asyncio
async def test_account_lockout_spans_ips(client):
    with patch("package.app.api.auth.acall_service", _backend(401)):
        codes = [(await _login(client, f"2.2.2.{i}")).status_code for i in range(21)]
    assert codes == [401] * 20 + [429]


@pytest.mark.asyncio
async def test_backend_errors_do_not_lock_the_account(client):
    with patch("package.app.api.auth.acall_service", _backend(503)):
        codes = [(await _login(client, "3.3.3.3")).status_code for _ in range(8)]
    assert codes == [503] * 8


@pytest.mark.asyncio
async def test_spoofed_forwarded_for_does_not_reset_ip_limit(client):
    with patch("package.app.api.auth.acall_service", _backend(401)):
        for i in range(31):
            res = await client.post(
                "/api/auth/login",
                json={"email": f"u{i}@example.com", "password": "x"},
                headers={"X-Real-IP": "4.4.4.4", "X-Forwarded-For": f"9.9.9.{i}"},
            )
    assert res.status_code == 429 and "retry-after" in res.headers


@pytest.mark.asyncio
async def test_captcha_required_on_signup_only(client):
    backend = _backend(401)
    with patch.object(protection.settings, "TURNSTILE_SECRET_KEY", "secret"), \
         patch("package.app.api.auth.acall_service", backend):
        signup = await client.post(
            "/api/auth/register",
            json={"email": "a@example.com", "display_name": "Test User", "password": "Str0ng!Passw0rd#1"},
            headers={"X-Real-IP": "5.5.5.5"},
        )
        assert signup.status_code == 400
        backend.assert_not_awaited()
        login = await _login(client, "5.5.5.5")
    assert login.status_code == 401
    backend.assert_awaited_once()
