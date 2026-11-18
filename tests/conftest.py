import pytest


@pytest.fixture(autouse=True)
def _fresh_router_circuit():
    """The router circuit breaker is process state; each test starts with a closed breaker."""
    from app.services import local_router
    local_router.reset_circuit()
    yield
    local_router.reset_circuit()


@pytest.fixture(autouse=True)
def _student_quota_for_fixture_accounts(monkeypatch):
    """Test accounts register with a password, which is the external quota (5) since 15/11/2026.
    Tests that are not about the quota keep the student limit; quota tests set both limits themselves."""
    from app.core.config import get_settings
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit_external", settings.chat_turn_limit)


@pytest.fixture(autouse=True)
def _fast_password_hashing(monkeypatch):
    """The production cost is deliberately slow; tests only need the same code path."""
    from app.services import auth
    auth._absent_account_hash.cache_clear()
    monkeypatch.setattr(auth, "SCRYPT_N", 2**10)
    yield
    auth._absent_account_hash.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_login_throttle():
    """Wrong-password counters are process state; each test starts clean."""
    from app.services.login_throttle import login_throttle
    login_throttle.clear()
    yield
    login_throttle.clear()


@pytest.fixture(autouse=True)
def _fresh_service_status():
    """The status answer is cached for a few seconds in process memory."""
    from app.services.service_status import reset_service_status
    reset_service_status()
    yield
    reset_service_status()
