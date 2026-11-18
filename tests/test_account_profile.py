"""Settings profile → chat: mapping, per-chat consent, and what the models receive."""
from types import SimpleNamespace

import pytest

from app.services import router_v3
from app.services.account_profile import chat_profile_from_user, has_profile, profile_for_prompt, profile_summary
from tests.test_api import api_client


def _user(**form):
    return SimpleNamespace(program="Công nghệ thông tin", form_profile=form or None)


def test_mapping_uses_only_cohort_program_and_study_mode_and_never_infers_year():
    full = chat_profile_from_user(_user(cohort="  K73 ", major="Sư phạm   Toán", training_mode="Chính quy",
                                        national_id_number="012345678901", phone_number="0900"))
    assert full == {"cohort": "k73", "program": "sư phạm toán", "study_mode": "chính quy", "year": None}
    assert profile_for_prompt(full) == {"cohort": "k73", "program": "sư phạm toán", "study_mode": "chính quy"}
    assert profile_summary(full) == "Khóa k73 · Ngành sư phạm toán · Hệ chính quy"
    # Without a declared major the account program is used; a blank account has no profile.
    assert chat_profile_from_user(_user())["program"] == "công nghệ thông tin"
    empty = chat_profile_from_user(SimpleNamespace(program="", form_profile={"cohort": "  "}))
    assert not has_profile(empty) and profile_summary(empty) == "" and profile_for_prompt(empty) == {}


def test_router_profile_starts_from_the_account_and_later_turns_still_win():
    base = {"cohort": "k73", "program": "công nghệ thông tin", "study_mode": None, "year": None}
    assert router_v3.chat_profile([], base=base) == {**router_v3.EMPTY_PROFILE, "cohort": "k73", "program": "công nghệ thông tin"}
    turn = dict(role="assistant", content={"tool_calls": [{"name": "__router_v3", "output": {"router_v3_view": {"profile_updates": {"cohort": "k75"}}}}]})
    merged = router_v3.chat_profile([turn], base=base)
    assert merged["cohort"] == "k75" and merged["program"] == "công nghệ thông tin"
    assert router_v3.chat_profile([turn]) == {**router_v3.EMPTY_PROFILE, "cohort": "k75"}


@pytest.mark.asyncio
async def test_profile_consent_is_per_chat_owner_only_and_gates_what_chat_receives(monkeypatch):
    from app.agents import advisor
    seen = {}

    async def fake_answer(message, student_id, db, session_id="default", profile=None):
        from app.schemas.api import AdvisorResponse
        seen[session_id] = profile
        return AdvisorResponse(status="UNKNOWN", intent="chat", summary="ok", request_id="req_test", session_id=session_id)

    monkeypatch.setattr(advisor, "answer", fake_answer)
    async with api_client() as client:
        preview = (await client.get("/api/advisor/account-profile")).json()
        assert preview["has_profile"] is True and preview["profile"]["program"] == "công nghệ thông tin"
        await client.patch("/api/auth/profile", json={"full_name": "Sinh viên kiểm thử", "username": "student_test",
                                                       "email": "stu900000044@hnue.edu.vn", "program": "Công nghệ thông tin",
                                                       "form_profile": {"cohort": "K73", "training_mode": "Chính quy"}})
        preview = (await client.get("/api/advisor/account-profile")).json()
        assert preview["summary"] == "Khóa k73 · Ngành công nghệ thông tin · Hệ chính quy"
        assert (await client.post("/api/advisor/sessions", json={"session_id": "p1"})).status_code == 200
        assert (await client.get("/api/advisor/sessions/p1")).json()["profile_consent"] is None
        # Not decided yet → nothing is sent.
        assert (await client.post("/api/advisor/chat", json={"session_id": "p1", "message": "học phí?"})).status_code == 200
        assert seen["p1"] is None
        consent = await client.post("/api/advisor/sessions/p1/profile-consent", json={"use_account_profile": True})
        assert consent.status_code == 200 and consent.json()["profile_consent"] is True
        assert (await client.get("/api/advisor/sessions/p1")).json()["profile_consent"] is True
        assert (await client.post("/api/advisor/chat", json={"session_id": "p1", "message": "học phí?"})).status_code == 200
        assert seen["p1"] == {"cohort": "k73", "program": "công nghệ thông tin", "study_mode": "chính quy", "year": None}
        # Another chat of the same account is asked separately; declining keeps the profile out.
        await client.post("/api/advisor/sessions", json={"session_id": "p2"})
        await client.post("/api/advisor/sessions/p2/profile-consent", json={"use_account_profile": False})
        await client.post("/api/advisor/chat", json={"session_id": "p2", "message": "học phí?"})
        assert seen["p2"] is None
        assert (await client.post("/api/advisor/sessions/p1/profile-consent", json={"use_account_profile": "yes"})).status_code == 422
        listed = (await client.get("/api/advisor/sessions")).json()
        assert {row["session_id"]: row["profile_consent"] for row in listed} == {"p1": True, "p2": False}
        second = await client.post("/api/auth/register", json={
            "full_name": "Tài khoản thứ hai", "username": "student_profile_other",
            "email": "stu900005048@hnue.edu.vn", "password": "second-password-123"})
        client.headers["Authorization"] = f"Bearer {second.json()['token']}"
        assert (await client.post("/api/advisor/sessions/p1/profile-consent", json={"use_account_profile": True})).status_code == 404
