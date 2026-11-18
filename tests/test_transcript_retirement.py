"""Regression checks for retiring transcript entrypoints while preserving stored rows."""
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.agents.session_store import session_store
from app.agents.tools import execute_tool
from app.main import app
from app.models.entities import (
    AppUser, CourseAttempt, StudyScenario, StudentProfile,
    UserTranscript, UserTranscriptRevision, UserTranscriptRow,
)
from app.schemas import AdvisorResponse
from app.data.seed import seed
from tests.test_api import api_client, TestSessionLocal


RETIRED_REQUESTS = [
    ("POST", "/api/seed"), ("GET", "/api/curricula"),
    ("GET", "/api/profiles"), ("POST", "/api/profiles"),
    ("GET", "/api/students/1/transcript"), ("GET", "/api/students/1/export"),
    ("POST", "/api/students/1/attempts"), ("POST", "/api/students/1/import/preview"),
    ("POST", "/api/students/1/import/commit"), ("GET", "/api/students/1/gpa"),
    ("GET", "/api/students/1/graduation"), ("GET", "/api/students/1/recommendations"),
    ("DELETE", "/api/students/1"), ("POST", "/api/gpa/plan"), ("POST", "/api/retakes/plan"),
    ("GET", "/api/careers"), ("GET", "/api/careers/match"),
    ("POST", "/api/scenarios"), ("GET", "/api/scenarios?student_id=1"),
    ("POST", "/api/scenarios/1/recalculate"),
    ("POST", "/api/advisor/transcript/paste"), ("POST", "/api/advisor/transcript/save"),
    ("POST", "/api/advisor/transcript/load"), ("GET", "/api/advisor/transcript/revisions"),
    ("POST", "/api/advisor/transcript/restore-preview"),
    ("POST", "/api/advisor/actions/confirm"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_retired_endpoints_are_unavailable_for_every_account_role(admin):
    async with api_client(admin=admin) as client:
        for method, path in RETIRED_REQUESTS:
            response = await client.request(method, path, json={})
            # The frontend StaticFiles mount rejects non-GET misses with 405.
            assert response.status_code in {404, 405}, (method, path, response.status_code)


def test_openapi_exposes_no_transcript_or_legacy_academic_contract():
    schema = app.openapi()
    paths = schema["paths"]
    assert not any(
        "transcript" in path or path.startswith((
            "/api/students", "/api/profiles", "/api/gpa", "/api/retakes",
            "/api/careers", "/api/scenarios", "/api/curricula", "/api/seed",
        )) for path in paths
    )
    for name in ("ChatIn", "AdvisorSessionIn", "AdvisorResponse"):
        properties = schema["components"]["schemas"][name]["properties"]
        assert not {"student_id", "copy_transcript_from", "transcript_version",
                    "saved_transcript_version", "transcript_is_draft"} & properties.keys()
    assert "/api/advisor/schedule" in paths
    assert "/api/knowledge/catalog" in paths
    assert "/api/auth/profile" in paths


def test_regulatory_sections_keep_current_source_evidence_after_retiring_grade_tools():
    from app.agents.advisor import AdvisorModelOutput, _attach_section_evidence
    parsed = AdvisorModelOutput(status="OK", intent="SOURCE_CONTENT", summary="Quy định từ nguồn",
        sections=[{"title": title, "content": "Nội dung quy định từ tài liệu mới."}
                  for title in ("Quy định học lại", "Điều kiện tốt nghiệp", "Yêu cầu học tập")])
    _attach_section_evidence(parsed, [{"call_id": "fresh-search", "name": "search_official_documents"}])
    assert all(section.evidence_tool_call_ids == ["fresh-search"] for section in parsed.sections)


@pytest.mark.asyncio
async def test_sessions_and_chat_do_not_hydrate_or_modify_stored_transcripts(monkeypatch):
    from app.agents import advisor

    async def fake_answer(message, student_id, db, session_id):
        assert student_id is None
        state = session_store.state(session_id)
        assert not {"transcript", "selected_student_id", "scenarios"} & state.keys()
        response = AdvisorResponse(status="OK", intent="CONVERSATION", summary="Xin chào",
                                   request_id=f"req_{uuid4().hex}", session_id=session_id)
        session_store.add_exchange(session_id, message, response.model_dump(mode="json"))
        return response

    monkeypatch.setattr(advisor, "answer", fake_answer)
    async with api_client(admin=True) as client:
        with TestSessionLocal() as db:
            seed(db)
            user = db.scalar(select(AppUser).where(AppUser.username == "student_test"))
            user_id = user.id
            profile = db.scalar(select(StudentProfile))
            db.add(StudyScenario(student_id=profile.id, name="Saved scenario", max_credits_per_semester=15,
                                 curriculum_version="synthetic", result={"preserved": True}))
            db.commit()
            saved_rows = [{"course_code": "TEST101", "credits": 3, "grade_point": 3, "letter_grade": "B"}]
            transcript = UserTranscript(owner_user_id=user_id, version=1)
            db.add(transcript)
            db.flush()
            transcript_id = transcript.id
            db.add(UserTranscriptRow(id=uuid4().hex, transcript_id=transcript_id, position=0, payload=saved_rows[0]))
            db.add(UserTranscriptRevision(transcript_id=transcript_id, version=1, operation="SAVE_PASTE", rows=saved_rows))
            db.commit()
            models = (StudentProfile, CourseAttempt, StudyScenario, UserTranscript,
                      UserTranscriptRow, UserTranscriptRevision)
            before_counts = {model.__tablename__: db.query(model).count() for model in models}
            before_rows = [row.payload for row in db.query(UserTranscriptRow).filter_by(transcript_id=transcript_id)]
            before_revisions = [(row.version, row.rows) for row in db.query(UserTranscriptRevision).filter_by(transcript_id=transcript_id)]

        sid = f"no-transcript-{uuid4().hex}"
        created = await client.post("/api/advisor/sessions", json={"session_id": sid})
        assert created.status_code == 200
        fetched = await client.get(f"/api/advisor/sessions/{sid}")
        listed = await client.get("/api/advisor/sessions")
        for state in (created.json(), fetched.json(), *listed.json()):
            assert not {"transcript", "scenarios", "selected_student_id",
                        "transcript_version", "transcript_rows"} & state.keys()
        chat = await client.post("/api/advisor/chat", json={"session_id": sid, "message": "Xin chào"})
        assert chat.status_code == 200
        assert not {"transcript_version", "saved_transcript_version",
                    "transcript_is_draft"} & chat.json().keys()
        assert (await client.post("/api/advisor/transcript/save", json={
            "session_id": sid, "transcript_version": 0, "saved_version": 1,
        })).status_code in {404, 405}
        with TestSessionLocal() as db:
            blocked, _ = execute_tool(name="restore_transcript_revision", arguments={"revision": 1},
                                      session_id=sid, db=db, request_id="retired-restore", confirmed=True)
            assert blocked["status"] == "UNSUPPORTED"
            assert [row.payload for row in db.query(UserTranscriptRow).filter_by(transcript_id=transcript_id)] == before_rows
            assert [(row.version, row.rows) for row in db.query(UserTranscriptRevision).filter_by(transcript_id=transcript_id)] == before_revisions
            assert {model.__tablename__: db.query(model).count() for model in models} == before_counts
