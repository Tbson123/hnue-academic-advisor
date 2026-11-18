import pytest

from tests.test_api import api_client


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_retired_profile_selection_and_transcript_copy_are_rejected(admin):
    async with api_client(admin=admin) as client:
        for payload in (
            {"session_id": "retired-profile", "student_id": 123},
            {"session_id": "retired-copy", "copy_transcript_from": "old"},
        ):
            assert (await client.post("/api/advisor/sessions", json=payload)).status_code == 422
        assert (await client.post("/api/advisor/chat", json={
            "session_id": "retired-chat", "student_id": 123, "message": "Xin chào",
        })).status_code == 422
        response = await client.post("/api/advisor/sessions", json={"session_id": "own-empty"})
        assert response.status_code == 200
        assert not {"transcript", "scenarios", "selected_student_id"} & response.json().keys()
