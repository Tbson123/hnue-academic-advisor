"""Quota ledger, Gemini token meter and the admin usage statistics."""
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.core.config import get_settings
from app.services.usage_meter import UsageMeter, meter_scope, usage_meter_var
from tests.test_api import TestSessionLocal, api_client


def _fake_model(*usages):
    messages = iter([AIMessage(content="ok", usage_metadata=dict(input_tokens=i, output_tokens=o, total_tokens=i + o),
                               response_metadata={"model_name": name}) for name, i, o in usages])
    return GenericFakeChatModel(messages=messages)


@pytest.mark.asyncio
async def test_meter_counts_every_model_call_inside_its_scope_only():
    model = _fake_model(("gemini-a", 100, 20), ("gemini-b", 30, 5), ("gemini-a", 1, 1))
    await model.ainvoke("ngoài phạm vi")  # not metered
    with meter_scope() as meter:
        assert usage_meter_var.get() is meter
        await model.ainvoke("trong phạm vi")
        await model.ainvoke("trong phạm vi")
    assert usage_meter_var.get() is None
    assert (meter.input_tokens, meter.output_tokens, meter.total_tokens) == (31, 6, 37)
    assert meter.by_model() == {
        "gemini-b": {"calls": 1, "input_tokens": 30, "output_tokens": 5, "total_tokens": 35},
        "gemini-a": {"calls": 1, "input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    empty = UsageMeter()
    assert empty.by_model() == {} and empty.total_tokens == 0


def _served_answers(monkeypatch):
    """A turn that was really answered; failures give the turn back (18/11/2026)."""
    from uuid import uuid4

    from app.agents import advisor
    from app.schemas.api import AdvisorResponse

    async def answer(message, _context, _db, session_id, **_kwargs):
        return AdvisorResponse(status="OK", intent="test", summary="Trả lời", request_id=f"req_{uuid4().hex[:12]}",
                               session_id=session_id)
    monkeypatch.setattr(advisor, "answer", answer)


def _no_model(monkeypatch):
    from app.agents import advisor
    monkeypatch.setattr(advisor, "get_settings", lambda: SimpleNamespace(google_api_key="", gemini_model=""))


@pytest.mark.asyncio
async def test_quota_blocks_the_next_turn_with_reset_time_and_counts_every_request(monkeypatch):
    _served_answers(monkeypatch)
    settings = get_settings()
    # The fixture account registered with a password, so it is on the external limit (15/11/2026).
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", 2)
    monkeypatch.setattr(settings, "chat_quota_window_hours", 24)
    async with api_client() as client:
        usage = (await client.get("/api/advisor/usage")).json()
        assert usage == {**usage, "limit": 2, "used": 0, "remaining": 2, "unlimited": False,
                         "percent_remaining": 100, "next_slot_at": None}
        for _ in range(2):
            assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200
        blocked = await client.post("/api/advisor/chat", json={"message": "Xin chào"})
        assert blocked.status_code == 429, blocked.text
        assert "hết 2 lượt hỏi trong 24 giờ" in blocked.json()["detail"]
        assert int(blocked.headers["Retry-After"]) > 0
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["used"], usage["remaining"], usage["percent_remaining"]) == (2, 0, 0)
        assert usage["next_slot_at"] is not None
        # The blocked request wrote nothing; the two served turns were recorded with their outcome.
        from app.models.entities import ChatUsageEvent
        with TestSessionLocal() as db:
            events = db.query(ChatUsageEvent).order_by(ChatUsageEvent.id).all()
        assert [event.status for event in events] == ["OK", "OK"]
        assert all(event.request_id and event.finished_at and event.duration_ms is not None for event in events)
        # A student may not read the admin statistics.
        assert (await client.get("/api/admin/usage/overview")).status_code == 403
        assert (await client.get("/api/admin/usage/users")).status_code == 403


@pytest.mark.asyncio
async def test_admin_is_recorded_but_never_blocked_and_sees_the_statistics(monkeypatch):
    _no_model(monkeypatch)
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit", 1)
    # The developer .env may carry list prices; this test starts from "no price configured".
    monkeypatch.setattr(settings, "gemini_price_input_per_million", None)
    monkeypatch.setattr(settings, "gemini_price_output_per_million", None)
    async with api_client(admin=True) as client:
        for _ in range(3):
            assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200
        usage = (await client.get("/api/advisor/usage")).json()
        assert usage["unlimited"] is True and usage["limit"] is None and usage["used"] == 0  # no model: failed turns are free
        overview = (await client.get("/api/admin/usage/overview?days=7")).json()
        assert overview["users"]["total"] == 1 and overview["users"]["admins"] == 1
        assert overview["turns"]["in_window"] == 3 and overview["turns"]["all_time"] == 3
        assert overview["turns"]["by_status"] == {"AI_UNAVAILABLE": 3}
        assert len(overview["by_day"]) == 7 and overview["by_day"][-1]["turns"] == 3
        assert overview["by_day"][-1]["total_users"] == 1 and overview["by_day"][-1]["active_users"] == 1
        assert overview["tokens"]["window_total"] == 0 and overview["tokens"]["price_configured"] is False
        assert overview["tokens"]["window_cost_usd"] is None
        users = (await client.get("/api/admin/usage/users")).json()
        assert users[0]["username"] == "student_test" and users[0]["turns"] == 3 and users[0]["role"] == "ADMIN"
        assert users[0]["last_turn_at"] is not None
        # With list prices configured the estimate appears, computed from tokens only.
        monkeypatch.setattr(settings, "gemini_price_input_per_million", 0.5)
        monkeypatch.setattr(settings, "gemini_price_output_per_million", 3.0)
        overview = (await client.get("/api/admin/usage/overview")).json()
        assert overview["tokens"]["price_configured"] is True and overview["tokens"]["window_cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_admin_active_30d_counts_thirty_days_even_when_the_chart_shows_seven():
    """16/11: active_7d/30d were taken from the events already cut to the chart window."""
    from datetime import UTC, datetime, timedelta

    from app.models.entities import AppUser, ChatUsageEvent

    async with api_client(admin=True) as client:
        with TestSessionLocal() as db:
            user_id = db.query(AppUser).filter(AppUser.username == "student_test").one().id
            db.add(ChatUsageEvent(user_id=user_id, session_id="usage_window", turn_id="t1", status="OK",
                                  created_at=datetime.now(UTC) - timedelta(days=20)))
            db.commit()
        for days in (7, 30):
            users = (await client.get(f"/api/admin/usage/overview?days={days}")).json()["users"]
            assert (users["active_7d"], users["active_30d"]) == (0, 1), days
