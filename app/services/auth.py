from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
from datetime import datetime, timedelta
from functools import lru_cache

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.entities import AppSession, AppUser


PASSWORD_SCHEME = "scrypt"
SCRYPT_N = 2**17
SCRYPT_R = 8
SCRYPT_P = 1
_SCRYPT_SLOTS = threading.BoundedSemaphore(4)
USERNAME_RE = re.compile(r"[a-z0-9._-]{3,30}")
LEGACY_STUDENT_LOGIN_RE = re.compile(r"stu[0-9]{6,12}@hnue\.edu\.vn")


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    # Each hash takes about 128 MiB, so a burst of logins must not run them all at once.
    with _SCRYPT_SLOTS:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p,
                              maxmem=128 * r * (n + p + 2))


def _encode_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"{PASSWORD_SCHEME}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def hash_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("Mật khẩu phải có ít nhất 10 ký tự")
    return _encode_password(password)


def password_hash_is_current(encoded: str) -> bool:
    return encoded.startswith(f"{PASSWORD_SCHEME}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}$")


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = encoded.split("$", 5)
        if scheme != PASSWORD_SCHEME:
            return False
        actual = _scrypt(password, _unb64(salt), int(n), int(r), int(p))
        return hmac.compare_digest(actual, _unb64(expected))
    except (TypeError, ValueError):
        return False


def normalize_username(username: str, *, allow_email: bool = True) -> str:
    normalized = username.strip().casefold()
    valid = bool(USERNAME_RE.fullmatch(normalized))
    if allow_email:
        valid = valid or bool(LEGACY_STUDENT_LOGIN_RE.fullmatch(normalized))
    if not valid:
        raise ValueError("Tên đăng nhập cần 3-30 ký tự: chữ thường, số, dấu chấm, gạch dưới hoặc gạch ngang")
    return normalized


def create_user(
    db: Session,
    username: str,
    password: str,
    role: str = "USER",
    *,
    full_name: str | None = None,
    email: str | None = None,
    student_id: str | None = None,
    program: str = "Công nghệ thông tin",
    google_subject: str | None = None,
) -> AppUser:
    normalized = normalize_username(username)
    normalized_role = role.strip().upper()
    if normalized_role not in {"ADMIN", "USER"}:
        raise ValueError("Role phải là ADMIN hoặc USER")
    if db.scalar(select(AppUser).where(AppUser.username == normalized)):
        raise ValueError("Tên đăng nhập đã tồn tại")
    row = AppUser(
        username=normalized,
        password_hash=hash_password(password),
        role=normalized_role,
        full_name=full_name.strip() if full_name else None,
        email=email.strip().casefold() if email else None,
        student_id=student_id.strip() if student_id else None,
        program=program.strip() or "Công nghệ thông tin",
        google_subject=google_subject.strip() if google_subject else None,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ValueError("Tên đăng nhập, email hoặc mã sinh viên đã tồn tại") from exc
    db.refresh(row)
    return row


@lru_cache(maxsize=1)
def _absent_account_hash() -> str:
    return _encode_password(secrets.token_urlsafe(32))


class AccountLocked(Exception):
    """The password is right but an administrator has locked this account."""


def login_account(db: Session, username: str, password: str) -> AppUser | None:
    identifier = username.strip().casefold()
    row = db.scalar(select(AppUser).where(or_(
        AppUser.username == identifier,
        AppUser.email == identifier,
    )))
    if row is None:
        # Spend the same time as a real check, so response time does not reveal which usernames exist.
        verify_password(password, _absent_account_hash())
        return None
    if not verify_password(password, row.password_hash):
        return None
    if not row.is_active:
        raise AccountLocked
    if not password_hash_is_current(row.password_hash):
        row.password_hash = _encode_password(password)  # older, weaker hashes are upgraded at the next sign-in
        db.commit()
    return row


def authenticate_user(db: Session, username: str, password: str) -> AppUser | None:
    try:
        return login_account(db, username, password)
    except AccountLocked:
        return None


def revoke_all_sessions(db: Session, user_id: int) -> int:
    """Sign the account out everywhere; the caller commits."""
    return db.execute(delete(AppSession).where(AppSession.user_id == user_id)).rowcount or 0


def issue_session(db: Session, user: AppUser, lifetime_hours: int) -> tuple[str, AppSession]:
    db.execute(delete(AppSession).where(AppSession.expires_at <= datetime.utcnow()))  # expired rows serve no purpose
    raw_token = secrets.token_urlsafe(32)
    row = AppSession(
        user_id=user.id,
        token_hash=hashlib.sha256(raw_token.encode("utf-8")).hexdigest(),
        expires_at=datetime.utcnow() + timedelta(hours=lifetime_hours),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return raw_token, row


def user_for_token(db: Session, raw_token: str) -> AppUser | None:
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    row = db.scalar(select(AppSession).where(AppSession.token_hash == token_hash))
    if row is None or row.expires_at <= datetime.utcnow():
        return None
    user = db.get(AppUser, row.user_id)
    return user if user and user.is_active else None


def revoke_other_sessions(db: Session, user_id: int, keep_raw_token: str) -> None:
    """Sign the account out everywhere except the session that made this request."""
    keep_hash = hashlib.sha256(keep_raw_token.encode("utf-8")).hexdigest()
    db.execute(delete(AppSession).where(AppSession.user_id == user_id, AppSession.token_hash != keep_hash))


def revoke_session(db: Session, raw_token: str) -> None:
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    row = db.scalar(select(AppSession).where(AppSession.token_hash == token_hash))
    if row is not None:
        db.delete(row)
        db.commit()


def bootstrap_admin(db: Session, username: str, password: str) -> AppUser | None:
    if not username or not password:
        return None
    normalized = username.strip().casefold()
    current = db.scalar(select(AppUser).where(AppUser.username == normalized))
    if current is not None:
        return current
    return create_user(db, normalized, password, "ADMIN")
