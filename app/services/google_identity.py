from __future__ import annotations

from dataclasses import dataclass

from google.auth.exceptions import GoogleAuthError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token


@dataclass(frozen=True)
class GoogleIdentity:
    subject: str
    email: str
    full_name: str | None


def verify_google_identity(credential: str, client_id: str) -> GoogleIdentity:
    """Verify a Google Identity Services ID token for this web client."""
    if not client_id.strip():
        raise RuntimeError("Đăng nhập Google chưa được cấu hình")
    try:
        claims = id_token.verify_oauth2_token(
            credential,
            google_requests.Request(),
            client_id.strip(),
        )
    except (GoogleAuthError, ValueError) as exc:
        raise ValueError("Phiên xác thực Google không hợp lệ hoặc đã hết hạn") from exc
    if claims.get("iss") not in {"accounts.google.com", "https://accounts.google.com"}:
        raise ValueError("Nguồn phát hành Google ID token không hợp lệ")
    if claims.get("email_verified") is not True:
        raise ValueError("Google chưa xác minh địa chỉ email này")
    subject = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().casefold()
    if not subject or not email:
        raise ValueError("Google không cung cấp đủ thông tin tài khoản")
    full_name = " ".join(str(claims.get("name") or "").split()) or None
    return GoogleIdentity(subject=subject, email=email, full_name=full_name)
