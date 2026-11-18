from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.session_store import session_store
from app.agents.tools import catalog, execute_tool
from app.core.database import Base


@pytest.fixture
def tool_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_id = f"tools-{uuid4().hex}"
    session_store.create(session_id)
    with Session(engine) as db:
        yield db, session_id
    engine.dispose()


def test_catalog_has_four_typed_read_only_tools_with_a_rate_guard():
    rows = catalog()
    by_name = {row["name"]: row for row in rows}
    assert set(by_name) == {
        "list_knowledge_catalog", "search_official_documents", "calculate_tuition",
        "get_class_schedule",
    }
    assert all(row["input_schema"] and row["output_schema"] for row in rows)
    assert all(row["mutating"] is False for row in rows)
    tuition_input = by_name["calculate_tuition"]["input_schema"]["properties"]
    assert set(tuition_input) == {"program", "cohort", "credits", "effective_on", "school_year"}
    assert "unit_price" not in tuition_input


@pytest.mark.parametrize("llm_only", [False, True])
@pytest.mark.parametrize("confirmed", [False, True])
@pytest.mark.parametrize("name", [
    "get_transcript", "get_academic_status", "lookup_academic_rules",
    "check_graduation_progress", "restore_transcript_revision", "commit_pasted_transcript",
    "import_transcript", "add_manual_attempt", "select_profile", "create_profile",
    "delete_profile", "calculate_gpa", "calculate_gpa_goal", "simulate_grades",
    "recommend_grade_improvements", "recommend_study_plan", "explore_careers",
    "list_careers", "match_career", "save_scenario", "recalculate_scenario",
])
def test_retired_tools_are_not_executable(tool_session, name, llm_only, confirmed):
    db, session_id = tool_session
    result, trace = execute_tool(
        name=name, arguments={}, session_id=session_id, db=db,
        request_id=f"req-{uuid4().hex}", llm_only=llm_only, confirmed=confirmed,
    )
    assert result["status"] == "UNSUPPORTED"
    assert trace["error"]["type"] == "UnsupportedTool"
    assert trace["output"] == result


def test_schedule_input_is_validated_before_execution(tool_session):
    db, session_id = tool_session
    result, trace = execute_tool(
        name="get_class_schedule", arguments={"scope": "DATE"}, session_id=session_id,
        db=db, request_id="invalid-schedule",
    )
    assert result["status"] == "INVALID_ARGUMENTS"
    assert trace["error"]["type"] == "ValidationError"


def test_non_finite_tool_number_is_rejected(tool_session):
    db, session_id = tool_session
    result, _ = execute_tool(
        name="calculate_tuition", arguments={"credits": float("nan")},
        session_id=session_id, db=db, request_id="non-finite",
    )
    assert result["status"] == "INVALID_ARGUMENTS"
