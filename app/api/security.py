from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.entities import AppUser
from app.services.auth import user_for_token


bearer = HTTPBearer(auto_error=False)


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> AppUser:
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise HTTPException(401, "Bạn cần đăng nhập để sử dụng module thông báo")
    user = user_for_token(db, credentials.credentials)
    if user is None:
        raise HTTPException(401, "Phiên đăng nhập không hợp lệ hoặc đã hết hạn")
    return user


def admin_user(user: AppUser = Depends(current_user)) -> AppUser:
    if user.role != "ADMIN":
        raise HTTPException(403, "Chức năng này chỉ dành cho Admin")
    return user
