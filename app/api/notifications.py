from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.security import admin_user, bearer, current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.models.entities import (AppSession, AppUser, CrawlRun,
                                 NotificationRecipient, PortalNotice)
from app.services.auth import (AccountLocked, create_user, hash_password,
                               issue_session, login_account, normalize_username,
                               revoke_other_sessions, revoke_session,
                               verify_password)
from app.services.chat_usage import is_external
from app.services.google_identity import verify_google_identity
from app.services.form_profile import FormProfile, PROFILE_FIELDS, profile_values
from app.services.login_throttle import login_throttle
from app.services.notifications import (add_recipient, claim_recipient,
                                        crawl_once, validate_student_email)


router = APIRouter(prefix="/api", tags=["notifications"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginIn(StrictModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


class RegisterIn(StrictModel):
    full_name: str = Field(min_length=2, max_length=160)
    username: str = Field(min_length=3, max_length=30)
    email: str = Field(min_length=1, max_length=160)
    password: str = Field(min_length=10, max_length=256)


class ProfileUpdateIn(StrictModel):
    full_name: str = Field(min_length=2, max_length=160)
    username: str = Field(min_length=3, max_length=80)
    email: str = Field(min_length=1, max_length=160)
    program: str = Field(default="Công nghệ thông tin", min_length=2, max_length=160)
    form_profile: FormProfile | None = None


class PasswordChangeIn(StrictModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=10, max_length=256)


class GoogleCredentialIn(StrictModel):
    credential: str = Field(min_length=100, max_length=10_000)


class RecipientIn(StrictModel):
    email: str = Field(min_length=1, max_length=160)


def _user(row: AppUser) -> dict:
    data = {
        "id": row.id,
        "username": row.username,
        "full_name": row.full_name,
        "email": row.email,
        "student_id": row.student_id,
        "program": row.program,
        "google_connected": bool(row.google_subject),
        "account_type": "external" if is_external(row) else "hnue",
        "role": row.role,
        "is_active": row.is_active,
        "created_at": row.created_at.isoformat() + "Z",
        "updated_at": row.updated_at.isoformat() + "Z",
    }
    data["form_profile"] = {key: value for key, value in profile_values(row).items()
                            if key in FormProfile.model_fields}
    return data


def _recipient(row: NotificationRecipient, owner: str | None = None) -> dict:
    return {
        "id": row.id,
        "email": row.email,
        "student_id": row.student_id,
        "is_active": row.is_active,
        "owner": owner,
        "created_at": row.created_at.isoformat() + "Z",
    }


def _notice(row: PortalNotice) -> dict:
    return {
        "id": row.id,
        "external_id": row.external_id,
        "category": row.category,
        "title": row.title,
        "summary": row.summary,
        "source_url": row.source_url,
        "links": row.links,
        "published_at": row.published_at.isoformat() + "Z",
        "label": row.label,
        "highlights": row.highlights or [],
        "highlight_mode": row.highlight_mode,
    }


@router.post("/auth/login")
def login(data: LoginIn, request: Request, db: Session = Depends(get_db)):
    client_ip = request.client.host if request.client else ""
    wait_seconds = login_throttle.retry_after(data.username, client_ip)
    if wait_seconds:
        raise HTTPException(429, f"Bạn đã nhập sai quá nhiều lần. Hãy thử lại sau {wait_seconds // 60 + 1} phút.",
                            headers={"Retry-After": str(wait_seconds)})
    try:
        user = login_account(db, data.username, data.password)
    except AccountLocked:
        raise HTTPException(403, "Tài khoản này đã bị khóa. Hãy liên hệ quản trị viên.") from None
    if user is None:
        login_throttle.record_failure(data.username, client_ip)
        raise HTTPException(401, "Tên đăng nhập hoặc mật khẩu không đúng")
    login_throttle.clear(data.username, client_ip)
    token, session = issue_session(db, user, get_settings().app_session_hours)
    return {"token": token, "expires_at": session.expires_at.isoformat() + "Z", "user": _user(user)}


@router.post("/auth/register", status_code=201)
def register(data: RegisterIn, db: Session = Depends(get_db)):
    try:
        email, student_id = _account_email(data.email)
        username = normalize_username(data.username, allow_email=False)
        user = create_user(
            db,
            username,
            data.password,
            "USER",
            full_name=data.full_name,
            email=email,
            student_id=student_id,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if student_id:
        try:
            add_recipient(db, user.id, email)
        except ValueError:
            pass  # someone else already subscribed this address; the account itself is fine
    token, session = issue_session(db, user, get_settings().app_session_hours)
    return {"token": token, "expires_at": session.expires_at.isoformat() + "Z", "user": _user(user)}


@router.get("/auth/google/config")
def google_config():
    settings = get_settings()
    client_id = settings.google_oauth_client_id.strip()
    return {"enabled": bool(client_id), "client_id": client_id, "quota": {
        "hnue": settings.chat_turn_limit, "external": settings.chat_turn_limit_external,
        "window_hours": settings.chat_quota_window_hours}}


EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def _account_email(value: str) -> tuple[str, str | None]:
    """Any email for a password account (never verified, so it gets the external quota);
    the student id is still read from stu[ID]@hnue.edu.vn for notices."""
    try:
        return validate_student_email(value)
    except ValueError:
        email = value.strip().casefold()
        if not EMAIL_RE.fullmatch(email):
            raise ValueError("Email không hợp lệ") from None
        return email, None


def _google_username(db: Session, email: str) -> str:
    local = re.sub(r"[^a-z0-9._-]", "", email.split("@", 1)[0].casefold())[:24]
    if len(local) < 3:
        local = (local + "user")[:24]
    candidate = local
    while db.scalar(select(AppUser).where(AppUser.username == candidate)):
        candidate = f"{local}_{secrets.token_hex(2)}"
    return candidate


@router.post("/auth/google")
def google_login(data: GoogleCredentialIn, db: Session = Depends(get_db)):
    """Any Google account with a verified email may sign in (user 15/11/2026).

    stu[ID]@hnue.edu.vn keeps the student id and the notification recipient; other @hnue.edu.vn
    addresses are school accounts without a student id; every other address is an external account
    whose chat quota is CHAT_TURN_LIMIT_EXTERNAL (see app/services/chat_usage.py).
    """
    settings = get_settings()
    try:
        identity = verify_google_identity(data.credential, settings.google_oauth_client_id)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(401, str(exc)) from exc
    try:
        email, student_id = validate_student_email(identity.email)
    except ValueError:
        email, student_id = identity.email, None

    by_subject = db.scalar(select(AppUser).where(AppUser.google_subject == identity.subject))
    by_email = db.scalar(select(AppUser).where(AppUser.email == email))
    if by_subject and by_email and by_subject.id != by_email.id:
        raise HTTPException(409, "Tài khoản Google và email đang thuộc hai hồ sơ khác nhau")
    user = by_subject or by_email
    if user is None:
        username = email.split("@", 1)[0] if student_id else _google_username(db, email)
        if db.scalar(select(AppUser).where(AppUser.username == username)):
            username = f"{student_id}_{secrets.token_hex(2)}"
        try:
            user = create_user(
                db,
                username,
                secrets.token_urlsafe(32),
                "USER",
                full_name=identity.full_name,
                email=email,
                student_id=student_id,
                google_subject=identity.subject,
            )
            if student_id:
                claim_recipient(db, user.id, email)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    else:
        if not user.is_active:
            raise HTTPException(403, "Tài khoản này đã bị khóa. Hãy liên hệ quản trị viên.")
        if user.google_subject and user.google_subject != identity.subject:
            raise HTTPException(409, "Email đã liên kết với một tài khoản Google khác")
        if not user.google_subject:
            # First Google link of a password account: its email was never verified, so whoever chose the
            # password may not own the mailbox. Google just proved ownership; drop the old password and sessions.
            user.password_hash = hash_password(secrets.token_urlsafe(32))
            db.execute(delete(AppSession).where(AppSession.user_id == user.id))
        user.google_subject = identity.subject
        user.email = email
        if student_id:
            user.student_id = student_id
        if not user.full_name and identity.full_name:
            user.full_name = identity.full_name
        db.commit()
        if student_id:
            claim_recipient(db, user.id, email)
        db.refresh(user)

    token, session = issue_session(db, user, settings.app_session_hours)
    return {"token": token, "expires_at": session.expires_at.isoformat() + "Z", "user": _user(user)}


@router.get("/auth/me")
def me(response: Response, user: AppUser = Depends(current_user)):
    response.headers["Cache-Control"] = "no-store"
    return _user(user)


@router.get("/auth/profile-fields")
def profile_fields(response: Response, _: AppUser = Depends(current_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"fields": PROFILE_FIELDS}


@router.patch("/auth/profile")
def update_profile(
    data: ProfileUpdateIn,
    response: Response,
    user: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if data.program.strip().casefold() != "công nghệ thông tin":
        raise HTTPException(422, "Ứng dụng hiện chỉ hỗ trợ chương trình Công nghệ thông tin")
    try:
        if user.google_subject:
            # The address was verified by Google and decides the chat quota; it cannot be edited here.
            if data.email.strip().casefold() != (user.email or ""):
                raise ValueError("Email đăng nhập Google không đổi được trong Cài đặt")
            email, student_id = user.email, user.student_id
        else:
            email, student_id = _account_email(data.email)
        requested_username = data.username.strip().casefold()
        username = (
            user.username
            if requested_username == user.username
            else normalize_username(requested_username, allow_email=False)
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    duplicate = db.scalar(select(AppUser).where(
        AppUser.email == email,
        AppUser.id != user.id,
    ))
    if duplicate:
        raise HTTPException(409, "Email đã được dùng bởi tài khoản khác")
    duplicate_username = db.scalar(select(AppUser).where(
        AppUser.username == username,
        AppUser.id != user.id,
    ))
    if duplicate_username:
        raise HTTPException(409, "Tên đăng nhập đã được sử dụng")
    recipient = db.scalar(select(NotificationRecipient).where(
        NotificationRecipient.owner_user_id == user.id,
    ))
    conflicting_recipient = db.scalar(select(NotificationRecipient).where(
        NotificationRecipient.email == email,
        NotificationRecipient.owner_user_id != user.id,
    ))
    if conflicting_recipient:
        raise HTTPException(409, "Email này đã có trong danh sách nhận thông báo")
    user.full_name = data.full_name.strip()
    user.username = username
    user.email = email
    user.student_id = student_id
    user.program = "Công nghệ thông tin"
    if "form_profile" in data.model_fields_set:
        user.form_profile = data.form_profile.model_dump(exclude_none=True) if data.form_profile else None
    if recipient and student_id:
        recipient.email = email
        recipient.student_id = student_id
        recipient.is_active = True
    elif recipient:
        recipient.is_active = False
    elif student_id:
        db.flush()
        add_recipient(db, user.id, email)
    db.commit()
    db.refresh(user)
    response.headers["Cache-Control"] = "no-store"
    return _user(user)


@router.post("/auth/change-password", status_code=204)
def change_password(
    data: PasswordChangeIn,
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    user: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(data.current_password, user.password_hash):
        raise HTTPException(422, "Mật khẩu hiện tại không đúng")
    try:
        user.password_hash = hash_password(data.new_password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    revoke_other_sessions(db, user.id, credentials.credentials)
    db.commit()


@router.post("/auth/logout", status_code=204)
def logout(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    _: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    revoke_session(db, credentials.credentials)


@router.get("/notifications")
def notices(
    limit: int = 50,
    _: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if not 1 <= limit <= 100:
        raise HTTPException(422, "limit phải nằm trong khoảng 1..100")
    threshold = datetime.utcnow() - timedelta(days=get_settings().notice_lookback_days)
    rows = list(db.scalars(select(PortalNotice).where(
        PortalNotice.published_at >= threshold,
        PortalNotice.duplicate_of_id.is_(None),
    ).order_by(PortalNotice.published_at.desc()).limit(limit)))
    return {"items": [_notice(row) for row in rows], "count": len(rows)}


@router.get("/notification-recipients")
def recipients(user: AppUser = Depends(current_user), db: Session = Depends(get_db)):
    rows = list(db.scalars(select(NotificationRecipient).where(
        NotificationRecipient.owner_user_id == user.id,
        NotificationRecipient.is_active.is_(True),
    ).order_by(NotificationRecipient.created_at.desc())))
    settings = get_settings()
    return {"items": [_recipient(row) for row in rows], "count": len(rows),
            "email_delivery_enabled": bool(settings.smtp_host and settings.smtp_from_email)}


@router.post("/notification-recipients", status_code=201)
def create_recipient(
    data: RecipientIn,
    user: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if user.role != "ADMIN" and data.email.strip().casefold() != (user.email or "").casefold():
        raise HTTPException(403, "Bạn chỉ có thể đăng ký nhận tin bằng email của chính tài khoản này")
    try:
        return _recipient(add_recipient(db, user.id, data.email))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/notification-recipients/{recipient_id}", status_code=204)
def delete_recipient(
    recipient_id: int,
    user: AppUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    row = db.get(NotificationRecipient, recipient_id)
    if row is None or (user.role != "ADMIN" and row.owner_user_id != user.id):
        raise HTTPException(404, "Không tìm thấy email nhận tin")
    row.is_active = False
    db.commit()


@router.get("/admin/crawl-runs")
def crawl_runs(_: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    rows = list(db.scalars(select(CrawlRun).order_by(CrawlRun.started_at.desc()).limit(100)))
    return {"items": [{
        "id": row.id,
        "status": row.status,
        "fetched_count": row.fetched_count,
        "inserted_count": row.inserted_count,
        "queued_email_count": row.queued_email_count,
        "sent_email_count": row.sent_email_count,
        "error_message": row.error_message,
        "started_at": row.started_at.isoformat() + "Z",
        "finished_at": row.finished_at.isoformat() + "Z" if row.finished_at else None,
    } for row in rows]}


@router.post("/admin/crawl")
def run_crawl(_: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    try:
        return crawl_once(db, get_settings()).__dict__
    except Exception as exc:
        raise HTTPException(502, f"Không thể đồng bộ HNUE: {str(exc)}") from exc


@router.get("/admin/recipients")
def all_recipients(_: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    rows = db.execute(select(NotificationRecipient, AppUser.username).join(
        AppUser, AppUser.id == NotificationRecipient.owner_user_id,
    ).order_by(NotificationRecipient.created_at.desc())).all()
    return {"items": [_recipient(recipient, owner) for recipient, owner in rows]}
