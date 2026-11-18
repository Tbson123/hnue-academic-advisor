from __future__ import annotations
from uuid import uuid4
from app.schemas.api import CancelChatIn
from app.services.chat_runs import chat_runs, ChatBusyError
from app.services.conversations import ConversationConflictError
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.api.security import admin_user, current_user
from app.models.entities import AppUser
from app.schemas import (AdvisorResponse, AdvisorSessionIn, AdvisorSessionRenameIn, ChatIn, ProfileConsentIn, Result,
                         ScheduleReplaceIn, ScheduleTextPreviewIn)

import asyncio

public_router = APIRouter(prefix="/api")
router = APIRouter(prefix="/api", dependencies=[Depends(current_user)])


@public_router.get("/health")
def health(): return {"status": "ok", "service": "HNUE AI Academic Advisor"}


@public_router.get("/status")
def status(response: Response, db: Session = Depends(get_db)):
    """What the interface warns about before someone asks. /health stays a plain liveness check for Docker."""
    from app.services.service_status import service_status
    response.headers["Cache-Control"] = "no-store"
    return service_status(db)


@public_router.get("/knowledge/assets/{digest}.png")
def knowledge_asset(digest: str):
    import re
    from app.core.config import get_settings
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise HTTPException(404, "Không tìm thấy ảnh nguồn")
    path = get_settings().knowledge_asset_path / f"{digest}.png"
    if not path.is_file():
        raise HTTPException(404, "Không tìm thấy ảnh nguồn")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "public, max-age=31536000, immutable"})


from app.services.knowledge_catalog import (
    CatalogRequest, CatalogPage, CatalogDetail, CATALOG_ERRORS, list_catalog, catalog_detail,
)


@router.get("/knowledge/catalog", response_model=CatalogPage)
def knowledge_catalog(request: CatalogRequest = Depends()):
    from app.core.config import get_settings
    from app.services.knowledge_store import knowledge_store_from_settings
    try:
        return list_catalog(knowledge_store_from_settings(get_settings()), request)
    except CATALOG_ERRORS:
        raise HTTPException(503, "Chưa truy cập được danh mục tài liệu đã lưu.") from None


@router.get("/knowledge/catalog/{item_id}", response_model=CatalogDetail)
def knowledge_catalog_item(item_id: str):
    import re
    from app.core.config import get_settings
    from app.services.knowledge_store import knowledge_store_from_settings
    if not re.fullmatch(r"[a-f0-9]{64}", item_id):
        raise HTTPException(404, "Không tìm thấy mục tài liệu")
    try:
        item = catalog_detail(knowledge_store_from_settings(get_settings()), item_id)
    except CATALOG_ERRORS:
        raise HTTPException(503, "Chưa truy cập được danh mục tài liệu đã lưu.") from None
    if item is None:
        raise HTTPException(404, "Không tìm thấy mục tài liệu")
    return item


def _ensure_owned_session(session_id: str, user: AppUser, *, create: bool = False) -> None:
    from app.agents.session_store import session_store
    if not session_store.authorize(session_id, user.id, create=create):
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
    session_store.create(
        session_id,
        schedule_key=f"user_{user.id}",
        owner_user_id=user.id,
    )


@router.post("/advisor/sessions", response_model=dict)
def create_advisor_session(
    data: AdvisorSessionIn,
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    session_id = data.session_id or f"session_{uuid4().hex[:12]}"
    try:
        state = session_store.create(
            session_id,
            schedule_key=f"user_{user.id}",
            owner_user_id=user.id,
        )
    except PermissionError as exc:
        raise HTTPException(404, str(exc)) from exc
    return state


@router.get("/advisor/sessions", response_model=list[dict])
def list_advisor_sessions(
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    return session_store.list(owner_user_id=user.id)


@router.get("/advisor/sessions/search", response_model=list[dict])
def search_advisor_sessions(q: str = "", limit: int = 20, user: AppUser = Depends(current_user)):
    from app.agents.session_store import session_store
    query = " ".join(q.split())
    if len(query) < 2:
        raise HTTPException(422, "Nhập ít nhất 2 ký tự để tìm trong lịch sử.")
    if len(query) > 200:
        raise HTTPException(422, "Từ khóa tìm kiếm quá dài (tối đa 200 ký tự).")
    return session_store.search(user.id, query, limit=max(1, min(limit, 50)))


@router.get("/advisor/sessions/{session_id}", response_model=dict)
def get_advisor_session(
    session_id: str,
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    _ensure_owned_session(session_id, user)
    return session_store.state(session_id)


@router.patch("/advisor/sessions/{session_id}", response_model=dict)
def rename_advisor_session(
    session_id: str,
    data: AdvisorSessionRenameIn,
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    _ensure_owned_session(session_id, user)
    try:
        state = session_store.rename(session_id, data.title)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except PermissionError:
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện") from None
    return {"session_id": session_id, "title": state["title"]}


@router.delete("/advisor/sessions/{session_id}", response_model=Result)
def delete_advisor_session(session_id: str, user: AppUser = Depends(current_user)):
    from app.agents.session_store import session_store
    _ensure_owned_session(session_id, user)
    try:
        chat_runs.ensure_idle(session_id)
    except ChatBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not session_store.delete(session_id):
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
    return Result(data={"session_id": session_id, "deleted": True})


@router.post("/advisor/schedule/preview-text", response_model=Result)
def preview_schedule_text(data: ScheduleTextPreviewIn, user: AppUser = Depends(current_user)):
    from app.agents.session_store import session_store
    from app.services.schedule import parse_pasted_schedule
    _ensure_owned_session(data.session_id, user, create=True)
    try:
        entries, warnings = parse_pasted_schedule(data.text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Result(
        status="NEEDS_REVIEW",
        data={"entries": [row.model_dump(mode="json") for row in entries]},
        warnings=warnings,
    )


@router.post("/advisor/schedule/preview-image", response_model=Result)
async def preview_schedule_image(
    session_id: str = Form(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from datetime import UTC, datetime
    from app.agents.session_store import session_store
    from app.core.config import get_settings
    from app.services.chat_usage import ChatQuotaExceeded, finish_turn, start_turn
    from app.services.schedule_vision import extract_schedule_image
    from app.services.usage_meter import meter_scope
    allowed = {"image/png", "image/jpeg", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(415, "Chỉ hỗ trợ ảnh PNG, JPEG hoặc WebP")
    content = await file.read(8 * 1024 * 1024 + 1)
    if len(content) > 8 * 1024 * 1024:
        raise HTTPException(413, "Ảnh lịch học tối đa 8 MB")
    signatures = {
        "image/png": content.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": content.startswith(b"\xff\xd8\xff"),
        "image/webp": content.startswith(b"RIFF") and content[8:12] == b"WEBP",
    }
    if not signatures.get(file.content_type, False):
        raise HTTPException(422, "Nội dung file không khớp định dạng ảnh đã khai báo")
    _ensure_owned_session(session_id, user, create=True)
    # Reading an image calls the vision model, so it spends a turn exactly like a chat question.
    try:
        usage_event_id = start_turn(db, user, session_id, f"schedule-image-{uuid4().hex}").id
    except ChatQuotaExceeded as exc:
        retry_after = max(1, int((exc.reset_at - datetime.now(UTC)).total_seconds()))
        raise HTTPException(429, str(exc), headers={"Retry-After": str(retry_after)}) from exc
    started_at, status = datetime.now(UTC), "ERROR"
    with meter_scope() as meter:
        try:
            entries, warnings = await extract_schedule_image(content, file.content_type, get_settings())
            status = "OK"
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        finally:
            try:
                finish_turn(db, usage_event_id, status=status, request_id=None, meter=meter, started_at=started_at)
            except Exception:
                db.rollback()  # the result must not fail because the meter could not be saved
    return Result(
        status="NEEDS_REVIEW",
        data={"entries": [row.model_dump(mode="json") for row in entries]},
        warnings=warnings,
    )


@router.get("/advisor/schedule", response_model=Result)
def get_advisor_schedule(
    session_id: str,
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    from app.services.schedule import list_schedule, query_schedule
    _ensure_owned_session(session_id, user)
    owner_key = f"user_{user.id}"
    entries = list_schedule(db, owner_key)
    upcoming = query_schedule(db, owner_key, "NEXT_CLASS")
    return Result(data={"entries": entries, "next_class": upcoming["classes"][0] if upcoming["classes"] else None})


@router.put("/advisor/schedule", response_model=Result)
def put_advisor_schedule(
    data: ScheduleReplaceIn,
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    from app.services.schedule import replace_schedule, serialize_entry
    _ensure_owned_session(data.session_id, user)
    owner_key = f"user_{user.id}"
    try:
        rows = replace_schedule(db, owner_key, data.entries)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Result(
        data={"entries": [serialize_entry(row) for row in rows], "count": len(rows)},
        provenance=["Lịch đã được người dùng xem trước và xác nhận lưu"],
    )


@router.delete("/advisor/schedule", response_model=Result)
def delete_advisor_schedule(
    session_id: str,
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    from app.models.entities import ClassScheduleEntry
    _ensure_owned_session(session_id, user)
    owner_key = f"user_{user.id}"
    deleted = db.query(ClassScheduleEntry).filter(
        ClassScheduleEntry.owner_key == owner_key,
    ).delete()
    db.commit()
    return Result(data={"deleted": deleted})


@router.get("/advisor/schedule.ics")
def export_advisor_schedule(
    session_id: str,
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from app.agents.session_store import session_store
    from app.services.schedule import schedule_as_ics
    _ensure_owned_session(session_id, user)
    content = schedule_as_ics(db, f"user_{user.id}")
    return Response(
        content=content,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hnue-lich-hoc.ics"'},
    )


@router.post("/advisor/chat", response_model=AdvisorResponse)
async def advisor_chat(
    data: ChatIn,
    db: Session = Depends(get_db),
    user: AppUser = Depends(current_user),
):
    from datetime import UTC, datetime
    from app.agents.advisor import answer
    from app.agents.session_store import session_store
    from app.services.account_profile import chat_profile_from_user
    from app.services.chat_usage import ChatQuotaExceeded, finish_turn, start_turn
    from app.services.usage_meter import meter_scope
    _ensure_owned_session(data.session_id, user, create=True)
    turn_id = data.turn_id or uuid4().hex
    bind = db.get_bind()
    try:
        chat_runs.ensure_idle(data.session_id)
    except ChatBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    # Every request that reaches here spends a turn, before any model is called.
    try:
        usage_event_id = start_turn(db, user, data.session_id, turn_id).id
    except ChatQuotaExceeded as exc:
        retry_after = max(1, int((exc.reset_at - datetime.now(UTC)).total_seconds()))
        raise HTTPException(429, str(exc), headers={"Retry-After": str(retry_after)}) from exc
    started_at = datetime.now(UTC)
    # The Settings profile reaches the models only after an explicit yes for this chat.
    chat_profile = (chat_profile_from_user(user)
                    if session_store.profile_consent(data.session_id) is True else None)

    async def work(initially_cancelled):
        # Own the DB session until this job finishes, even if its HTTP client disconnects.
        with Session(bind=bind, autoflush=False, expire_on_commit=False) as run_db:
            status, request_id = "ERROR", None
            with meter_scope() as meter:
                try:
                    if data.edit_from_sequence is not None:
                        session_store.rewind(data.session_id, data.edit_from_sequence, data.expected_last_request_id)
                    with session_store.turn_context(data.session_id):
                        try:
                            if initially_cancelled:
                                raise asyncio.CancelledError
                            # Only pass the profile when there is one; older test doubles of answer() have no such argument.
                            response = await answer(data.message, None, run_db, data.session_id,
                                                    **({"profile": chat_profile} if chat_profile else {}))
                        except asyncio.CancelledError:
                            session_store.cancel_turn(data.session_id)
                            response = AdvisorResponse(status="CANCELLED", intent="cancelled", summary="Đã dừng trả lời.",
                                request_id=f"req_{uuid4().hex[:12]}", session_id=data.session_id)
                            session_store.add_exchange(data.session_id, data.message, response.model_dump(mode="json"))
                    status, request_id = response.status, response.request_id
                finally:
                    try:
                        finish_turn(run_db, usage_event_id, status=status, request_id=request_id,
                                    meter=meter, started_at=started_at)
                    except Exception:
                        run_db.rollback()  # the answer must not fail because the meter could not be saved
            return response

    try:
        return await chat_runs.run(data.session_id, user.id, turn_id, work)
    except (ChatBusyError, ConversationConflictError) as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/advisor/account-profile", response_model=dict)
def advisor_account_profile(user: AppUser = Depends(current_user)):
    """What chat would use from Settings, so the person can see it before agreeing."""
    from app.services.account_profile import chat_profile_from_user, has_profile, profile_summary
    profile = chat_profile_from_user(user)
    return {"profile": profile, "has_profile": has_profile(profile), "summary": profile_summary(profile)}


@router.post("/advisor/sessions/{session_id}/profile-consent", response_model=dict)
def set_profile_consent(session_id: str, data: ProfileConsentIn, user: AppUser = Depends(current_user)):
    from app.agents.session_store import session_store
    _ensure_owned_session(session_id, user)
    session_store.set_profile_consent(session_id, data.use_account_profile)
    return {"session_id": session_id, "profile_consent": data.use_account_profile}


@router.get("/advisor/usage", response_model=dict)
def advisor_usage(db: Session = Depends(get_db), user: AppUser = Depends(current_user)):
    from app.services.chat_usage import usage_summary
    return usage_summary(db, user)


@router.get("/admin/usage/overview", response_model=dict)
def admin_usage_overview(days: int = 30, db: Session = Depends(get_db), _: AppUser = Depends(admin_user)):
    from app.services.chat_usage import admin_overview
    return admin_overview(db, days)


@router.get("/admin/usage/users", response_model=list[dict])
def admin_usage_users(days: int = 30, db: Session = Depends(get_db), _: AppUser = Depends(admin_user)):
    from app.services.chat_usage import admin_users
    return admin_users(db, days)


@router.post("/advisor/sessions/{session_id}/cancel", response_model=dict)
async def cancel_advisor_chat(session_id: str, data: CancelChatIn, user: AppUser = Depends(current_user)):
    _ensure_owned_session(session_id, user)
    stopped = await chat_runs.cancel(session_id, user.id, data.turn_id)
    return {"status": "CANCELLED" if stopped else "NOT_RUNNING"}


@router.get('/advisor/sessions/{session_id}/progress', response_model=dict)
def advisor_progress(session_id: str, turn_id: str, user: AppUser = Depends(current_user)):
    _ensure_owned_session(session_id, user)
    return chat_runs.progress(session_id, user.id, turn_id)
