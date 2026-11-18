"""Explicit, account-owned permission for summarizing a conversation with the model."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, StrictBool

from app.api.security import current_user
from app.api.routes import _ensure_owned_session
from app.agents.session_store import session_store
from app.models.entities import AppUser


router = APIRouter(prefix="/api")


class SummaryConsentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allow_model_summary: StrictBool


@router.post("/advisor/sessions/{session_id}/context-consent", response_model=dict)
def set_summary_consent(session_id: str, data: SummaryConsentIn,
                        user: AppUser = Depends(current_user)):
    _ensure_owned_session(session_id, user)
    session_store.set_summary_consent(session_id, data.allow_model_summary)
    return {"session_id": session_id,
            "summary_model_consent": data.allow_model_summary}
