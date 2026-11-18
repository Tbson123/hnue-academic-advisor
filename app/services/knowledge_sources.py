"""Canonical identities for archive source URLs, without fetching remote content."""
from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def canonical_source_url(value: str) -> str:
    """Normalize harmless URL variations while preserving document query values."""
    if not isinstance(value, str):
        raise ValueError("Nguồn tài liệu phải là URL HTTP(S)")
    value = value.strip()
    if not value or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value) or "\\" in value:
        raise ValueError("URL nguồn không hợp lệ")
    try:
        parsed = urlsplit(value)
        scheme, host = parsed.scheme.lower(), parsed.hostname
        if scheme not in {"http", "https"} or not host or parsed.username is not None or parsed.password is not None:
            raise ValueError("URL nguồn phải là HTTP(S), không có thông tin đăng nhập")
        port = parsed.port
        host = host.encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError) as exc:
        raise ValueError("URL nguồn phải là HTTP(S) hợp lệ, không có thông tin đăng nhập") from exc
    authority = f"[{host}]" if ":" in host else host
    if port is not None and (scheme, port) not in {("http", 80), ("https", 443)}:
        authority += f":{port}"
    query = urlencode([(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
                       if key.lower() != "usp" and not key.lower().startswith("utm_")])
    return urlunsplit((scheme, authority, parsed.path.rstrip("/"), query, ""))
