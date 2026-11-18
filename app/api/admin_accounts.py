"""Account management for administrators: find, lock, sign out and reset the password of an account."""
from __future__ import annotations

import logging
import secrets
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.security import admin_user
from app.core.config import get_settings
from app.core.database import get_db
from app.models.entities import AppSession, AppUser
from app.services.auth import hash_password, revoke_all_sessions
from app.services.chat_usage import account_activity, is_external, turn_limit
from app.services.login_throttle import login_throttle

router = APIRouter(prefix="/api/admin/accounts", tags=["admin"])
logger = logging.getLogger("uvicorn.error")

MAX_LISTED_ACCOUNTS = 100
# No characters that are easy to confuse when an administrator reads the password out to someone.
TEMPORARY_PASSWORD_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"


def _temporary_password() -> str:
    groups = ("".join(secrets.choice(TEMPORARY_PASSWORD_ALPHABET) for _ in range(4)) for _ in range(4))
    return "-".join(groups)


def _accounts(db: Session, rows: list[AppUser]) -> list[dict]:
    ids = [row.id for row in rows]
    activity = account_activity(db, ids)
    sessions = dict(db.execute(select(AppSession.user_id, func.count(AppSession.id)).where(
        AppSession.user_id.in_(ids), AppSession.expires_at > datetime.utcnow(),
    ).group_by(AppSession.user_id)).all()) if ids else {}
    settings = get_settings()
    return [{
        "id": row.id,
        "username": row.username,
        "full_name": row.full_name,
        "email": row.email,
        "student_id": row.student_id,
        "role": row.role,
        "is_active": row.is_active,
        "google_connected": bool(row.google_subject),
        "account_type": "external" if is_external(row) else "hnue",
        "created_at": row.created_at.isoformat() + "Z",
        "turns_used": activity.get(row.id, {}).get("used", 0),
        "turn_limit": None if row.role == "ADMIN" else turn_limit(row, settings),
        "last_turn_at": activity.get(row.id, {}).get("last_turn_at"),
        "active_sessions": int(sessions.get(row.id, 0)),
    } for row in rows]


def _target(db: Session, account_id: int) -> AppUser:
    row = db.get(AppUser, account_id)
    if row is None:
        raise HTTPException(404, "Không tìm thấy tài khoản")
    return row


def _other_account(db: Session, account_id: int, admin: AppUser, refusal: str) -> AppUser:
    """An administrator cannot act on the account in use, so at least one administrator always stays signed in."""
    if account_id == admin.id:
        raise HTTPException(409, refusal)
    return _target(db, account_id)


@router.get("")
def list_accounts(
    q: str = Query(default="", max_length=80),
    status: Literal["all", "active", "locked"] = "all",
    _: AppUser = Depends(admin_user),
    db: Session = Depends(get_db),
):
    conditions = []
    term = q.strip()
    if term:
        pattern = "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        conditions.append(or_(*(column.ilike(pattern, escape="\\") for column in (
            AppUser.username, AppUser.full_name, AppUser.email, AppUser.student_id))))
    counts = dict(db.execute(select(AppUser.is_active, func.count(AppUser.id)).where(*conditions)
                             .group_by(AppUser.is_active)).all())
    active, locked = int(counts.get(True, 0)), int(counts.get(False, 0))
    if status != "all":
        conditions.append(AppUser.is_active.is_(status == "active"))
    rows = list(db.scalars(select(AppUser).where(*conditions).order_by(AppUser.id.desc()).limit(MAX_LISTED_ACCOUNTS)))
    return {"items": _accounts(db, rows), "counts": {"all": active + locked, "active": active, "locked": locked},
            "limit": MAX_LISTED_ACCOUNTS}


@router.post("/{account_id}/lock")
def lock_account(account_id: int, admin: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    row = _other_account(db, account_id, admin, "Bạn không thể tự khóa tài khoản đang dùng")
    row.is_active = False
    revoke_all_sessions(db, row.id)
    db.commit()
    logger.info("Admin %s locked account %s", admin.id, row.id)
    return _accounts(db, [row])[0]


@router.post("/{account_id}/unlock")
def unlock_account(account_id: int, admin: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    row = _target(db, account_id)
    row.is_active = True
    db.commit()
    logger.info("Admin %s unlocked account %s", admin.id, row.id)
    return _accounts(db, [row])[0]


@router.post("/{account_id}/sign-out")
def sign_out_account(account_id: int, admin: AppUser = Depends(admin_user), db: Session = Depends(get_db)):
    row = _other_account(db, account_id, admin, "Hãy dùng nút Đăng xuất để thoát tài khoản đang dùng")
    signed_out = revoke_all_sessions(db, row.id)
    db.commit()
    logger.info("Admin %s signed out account %s", admin.id, row.id)
    return {"signed_out": signed_out, "account": _accounts(db, [row])[0]}


@router.post("/{account_id}/reset-password")
def reset_account_password(
    account_id: int,
    response: Response,
    admin: AppUser = Depends(admin_user),
    db: Session = Depends(get_db),
):
    row = _other_account(db, account_id, admin, "Hãy đổi mật khẩu của bạn trong Cài đặt")
    if row.google_subject:
        # A password here would open an account whose owner was proved by Google.
        raise HTTPException(409, "Tài khoản này đăng nhập bằng Google nên không dùng mật khẩu")
    temporary_password = _temporary_password()
    row.password_hash = hash_password(temporary_password)
    revoke_all_sessions(db, row.id)
    db.commit()
    for identifier in filter(None, (row.username, row.email)):
        login_throttle.clear(identifier)
    logger.info("Admin %s reset the password of account %s", admin.id, row.id)
    response.headers["Cache-Control"] = "no-store"
    return {"temporary_password": temporary_password, "account": _accounts(db, [row])[0]}
