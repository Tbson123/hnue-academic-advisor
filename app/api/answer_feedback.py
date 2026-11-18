"""Ratings people send about an answer, and the administrator's view of them."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session, aliased

from app.api.routes import _ensure_owned_session
from app.api.security import admin_user, current_user
from app.core.database import get_db
from app.models.entities import AnswerFeedback, AppUser, ChatConversation, ChatMessage

router = APIRouter(prefix="/api", tags=["feedback"])

EXCERPT_CHARACTERS = 600
MAX_LISTED_FEEDBACK = 50


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rating: Literal["UP", "DOWN"]
    comment: str | None = Field(default=None, max_length=500)

    @field_validator("comment")
    @classmethod
    def _blank_comment_is_none(cls, value):
        return (value or "").strip() or None


def _answer_exists(db: Session, session_id: str, request_id: str) -> bool:
    return db.scalar(select(ChatMessage.id).where(
        ChatMessage.conversation_id == session_id, ChatMessage.request_id == request_id,
        ChatMessage.role == "assistant")) is not None


@router.get("/advisor/sessions/{session_id}/feedback")
def session_feedback(session_id: str, user: AppUser = Depends(current_user), db: Session = Depends(get_db)):
    _ensure_owned_session(session_id, user)
    rows = db.execute(select(AnswerFeedback.request_id, AnswerFeedback.rating).where(
        AnswerFeedback.conversation_id == session_id, AnswerFeedback.user_id == user.id)).all()
    return {"items": {request_id: rating for request_id, rating in rows}}


@router.put("/advisor/sessions/{session_id}/feedback/{request_id}")
def save_feedback(session_id: str, request_id: str, data: FeedbackIn,
                  user: AppUser = Depends(current_user), db: Session = Depends(get_db)):
    _ensure_owned_session(session_id, user)
    if not _answer_exists(db, session_id, request_id):
        raise HTTPException(404, "Không tìm thấy câu trả lời này")
    now = datetime.now(UTC)
    row = db.scalar(select(AnswerFeedback).where(
        AnswerFeedback.conversation_id == session_id, AnswerFeedback.request_id == request_id))
    if row is None:
        row = AnswerFeedback(user_id=user.id, conversation_id=session_id, request_id=request_id, created_at=now)
        db.add(row)
    row.rating, row.comment, row.updated_at = data.rating, data.comment, now
    db.commit()
    return {"request_id": request_id, "rating": row.rating}


@router.delete("/advisor/sessions/{session_id}/feedback/{request_id}", status_code=204)
def delete_feedback(session_id: str, request_id: str,
                    user: AppUser = Depends(current_user), db: Session = Depends(get_db)):
    _ensure_owned_session(session_id, user)
    row = db.scalar(select(AnswerFeedback).where(
        AnswerFeedback.conversation_id == session_id, AnswerFeedback.request_id == request_id,
        AnswerFeedback.user_id == user.id))
    if row is not None:
        db.delete(row)
        db.commit()


@router.get("/admin/feedback")
def admin_feedback(rating: Literal["all", "UP", "DOWN"] = "all", limit: int = Query(default=MAX_LISTED_FEEDBACK, ge=1, le=MAX_LISTED_FEEDBACK),
                   _: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    """Only answers that still exist: a deleted chat or an edited turn takes its rating out of this view."""
    answer, question = aliased(ChatMessage), aliased(ChatMessage)
    visible = (select(AnswerFeedback.id).join(answer, and_(
        answer.conversation_id == AnswerFeedback.conversation_id, answer.request_id == AnswerFeedback.request_id,
        answer.role == "assistant")).join(ChatConversation, and_(
            ChatConversation.id == AnswerFeedback.conversation_id, ChatConversation.deleted_at.is_(None))))
    counts = dict(db.execute(select(AnswerFeedback.rating, func.count(AnswerFeedback.id)).where(
        AnswerFeedback.id.in_(visible)).group_by(AnswerFeedback.rating)).all())
    query = (select(AnswerFeedback, AppUser.username, AppUser.full_name, answer.content_text, question.content_text)
             .join(AppUser, AppUser.id == AnswerFeedback.user_id)
             .join(answer, and_(answer.conversation_id == AnswerFeedback.conversation_id,
                                answer.request_id == AnswerFeedback.request_id, answer.role == "assistant"))
             .outerjoin(question, and_(question.conversation_id == answer.conversation_id,
                                       question.sequence == answer.sequence - 1, question.role == "user"))
             .where(AnswerFeedback.id.in_(visible)).order_by(AnswerFeedback.updated_at.desc(), AnswerFeedback.id.desc())
             .limit(limit))
    if rating != "all":
        query = query.where(AnswerFeedback.rating == rating)
    return {"counts": {"UP": int(counts.get("UP", 0)), "DOWN": int(counts.get("DOWN", 0))}, "items": [{
        "id": row.id, "rating": row.rating, "comment": row.comment, "updated_at": row.updated_at.isoformat(),
        "account": full_name or username, "question": (asked or "")[:EXCERPT_CHARACTERS],
        "answer": (answered or "")[:EXCERPT_CHARACTERS],
    } for row, username, full_name, answered, asked in db.execute(query).all()]}
