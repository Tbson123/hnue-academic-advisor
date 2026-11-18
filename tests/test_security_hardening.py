"""Browser headers, password hashing cost, login limits and secrets mounted as files."""
import re
from pathlib import Path

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.models.entities import AppUser
from app.services import auth
from app.services.login_throttle import MAX_ADDRESS_FAILURES, MAX_FAILURES, WINDOW_SECONDS, LoginThrottle
from tests.test_api import TestSessionLocal, api_client


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/health", "/api/auth/me"])
async def test_every_response_carries_the_browser_protections(path):
    async with api_client() as client:
        headers = (await client.get(path)).headers
    assert headers["x-frame-options"] == "DENY" and headers["x-content-type-options"] == "nosniff"
    policy = headers["content-security-policy"]
    assert "frame-ancestors 'none'" in policy and "object-src 'none'" in policy
    assert "script-src 'self' https://accounts.google.com/gsi/client" in policy
    assert "unsafe-eval" not in policy and "unsafe-inline" not in policy.split("script-src")[1].split(";")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_api_description_pages_are_off_by_default(path):
    async with api_client() as client:
        assert (await client.get(path)).status_code == 404


def test_production_password_cost_meets_the_owasp_recommendation():
    source = Path(auth.__file__).read_text(encoding="utf-8")
    assert re.search(r"^SCRYPT_N = 2\*\*17$", source, re.M) and re.search(r"^SCRYPT_R = 8$", source, re.M)


@pytest.mark.asyncio
async def test_an_older_password_hash_is_upgraded_at_the_next_sign_in(monkeypatch):
    async with api_client() as client:
        with TestSessionLocal() as db:
            old_hash = db.scalar(select(AppUser.password_hash).where(AppUser.username == "student_test"))
        monkeypatch.setattr(auth, "SCRYPT_N", 2**11)
        credentials = {"username": "student_test", "password": "test-password-123"}
        assert (await client.post("/api/auth/login", json=credentials)).status_code == 200
        with TestSessionLocal() as db:
            new_hash = db.scalar(select(AppUser.password_hash).where(AppUser.username == "student_test"))
        assert new_hash != old_hash and new_hash.startswith("scrypt$2048$") and auth.verify_password("test-password-123", new_hash)
        assert (await client.post("/api/auth/login", json=credentials)).status_code == 200


@pytest.mark.asyncio
async def test_wrong_password_does_not_upgrade_the_hash(monkeypatch):
    async with api_client() as client:
        with TestSessionLocal() as db:
            old_hash = db.scalar(select(AppUser.password_hash).where(AppUser.username == "student_test"))
        monkeypatch.setattr(auth, "SCRYPT_N", 2**11)
        await client.post("/api/auth/login", json={"username": "student_test", "password": "wrong-password-1"})
        with TestSessionLocal() as db:
            assert db.scalar(select(AppUser.password_hash).where(AppUser.username == "student_test")) == old_hash


def test_unknown_username_still_runs_a_password_check(monkeypatch):
    calls = []
    original = auth.verify_password
    monkeypatch.setattr(auth, "verify_password", lambda password, encoded: calls.append(encoded) or original(password, encoded))
    with TestSessionLocal() as db:
        from app.core.database import Base
        from tests.test_api import TEST_ENGINE
        Base.metadata.create_all(TEST_ENGINE)
        assert auth.login_account(db, "khong_ton_tai", "wrong-password-1") is None
    assert len(calls) == 1


def test_guessing_from_one_address_does_not_lock_the_owner_elsewhere():
    throttle = LoginThrottle(clock=lambda: 0.0)
    for _ in range(MAX_FAILURES):
        throttle.record_failure("admin", "203.0.113.9")
    assert throttle.retry_after("admin", "203.0.113.9") == WINDOW_SECONDS
    assert throttle.retry_after("admin", "198.51.100.7") == 0


def test_one_address_cannot_try_many_accounts():
    throttle = LoginThrottle(clock=lambda: 0.0)
    for index in range(MAX_ADDRESS_FAILURES):
        throttle.record_failure(f"user{index}", "203.0.113.9")
    assert throttle.retry_after("another_account", "203.0.113.9") == WINDOW_SECONDS
    assert throttle.retry_after("another_account", "198.51.100.7") == 0


def test_a_correct_sign_in_does_not_reset_the_address_limit():
    throttle = LoginThrottle(clock=lambda: 0.0)
    for index in range(MAX_ADDRESS_FAILURES):
        throttle.record_failure("victim" if index % 2 else f"user{index}", "203.0.113.9")
    throttle.clear("attacker_own_account", "203.0.113.9")
    assert throttle.retry_after("someone_else", "203.0.113.9") == WINDOW_SECONDS


def test_an_administrator_reset_clears_the_account_on_every_address():
    throttle = LoginThrottle(clock=lambda: 0.0)
    for address in ("203.0.113.9", "198.51.100.7"):
        for _ in range(MAX_FAILURES):
            throttle.record_failure("sv", address)
    throttle.clear("sv")
    assert throttle.retry_after("sv", "203.0.113.9") == 0 and throttle.retry_after("sv", "198.51.100.7") == 0


def test_secrets_are_read_from_mounted_files(tmp_path):
    password, api_key = tmp_path / "password", tmp_path / "key"
    password.write_text("mat-khau-tu-file\n"), api_key.write_text("khoa-tu-file")
    settings = Settings(_env_file=None, hnue_password_file=password, dtdh_api_key_file=api_key, hnue_username="sv")
    assert settings.portal_password == "mat-khau-tu-file" and settings.dtdh_api_key.get_secret_value() == "khoa-tu-file"


def test_an_empty_secret_file_does_not_erase_a_configured_value(tmp_path):
    empty = tmp_path / "empty"
    empty.write_text("")
    settings = Settings(_env_file=None, hnue_password="tu-bien-moi-truong", hnue_password_file=empty)
    assert settings.hnue_password.get_secret_value() == "tu-bien-moi-truong"
