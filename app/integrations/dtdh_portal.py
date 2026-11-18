from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import httpx


class DTDHPortalError(RuntimeError):
    pass


class DTDHConfigurationError(DTDHPortalError):
    pass


class DTDHAuthenticationError(DTDHPortalError):
    pass


class DTDHProtocolError(DTDHPortalError):
    pass


@dataclass(frozen=True)
class PortalNoticeCandidate:
    source: str
    external_id: str
    category: str | None
    title: str
    summary: str
    body_text: str
    source_url: str
    links: list[str]
    published_at: datetime
    payload_hash: str
    category_id: int | None = None

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


class _SafeTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "iframe"}:
            self._ignored_depth += 1
            return
        if tag in {"p", "br", "li", "div", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href and urlparse(href).scheme in {"http", "https"}:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "iframe"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag in {"p", "li", "div", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self.parts.append(data)

    def result(self) -> tuple[str, list[str]]:
        lines = [" ".join(line.split()) for line in "".join(self.parts).splitlines()]
        text = "\n".join(line for line in lines if line).strip()
        return text, list(dict.fromkeys(self.links))[:30]


def html_to_text_and_links(value: str | None) -> tuple[str, list[str]]:
    parser = _SafeTextParser()
    parser.feed(value or "")
    parser.close()
    return parser.result()


def _portal_datetime(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise DTDHProtocolError("Thông báo HNUE thiếu UpdateDate hợp lệ")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DTDHProtocolError("Thông báo HNUE có UpdateDate không đọc được") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo("Asia/Bangkok"))
    return parsed.astimezone(timezone.utc).replace(tzinfo=None)


class DTDHPortalClient:
    """Read-only client mirroring the API calls made by dtdh.hnue.edu.vn."""

    def __init__(
        self,
        *,
        username: str,
        password: str,
        api_key: str,
        client_id: str = "tmu",
        api_base_url: str = "https://uisapi.hnue.edu.vn/api/",
        web_base_url: str = "https://dtdh.hnue.edu.vn/",
        timeout_seconds: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        missing = [name for name, value in (
            ("DTDH_USERNAME/HNUE_USERNAME", username),
            ("DTDH_PASSWORD/HNUE_PASSWORD", password),
            ("DTDH_API_KEY", api_key),
        ) if not value]
        if missing:
            raise DTDHConfigurationError("Thiếu cấu hình: " + ", ".join(missing))
        self._username = username
        self._password = password
        self._web_base_url = web_base_url.rstrip("/") + "/"
        self._client = httpx.Client(
            base_url=api_base_url.rstrip("/") + "/",
            headers={
                "content-type": "application/json",
                "apiKey": api_key,
                "clientId": client_id,
                "user-agent": "HNUE-Academic-Advisor/1.0 read-only-notice-worker",
            },
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )
        self._authenticated = False

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "DTDHPortalClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def authenticate(self) -> None:
        try:
            response = self._client.post(
                "authenticate/authpsc",
                json={"username": self._username, "password": self._password},
            )
        except httpx.HTTPError as exc:
            raise DTDHPortalError("Không kết nối được API xác thực HNUE") from exc
        if response.status_code in {400, 401, 403}:
            raise DTDHAuthenticationError("Tài khoản hoặc mật khẩu HNUE không hợp lệ")
        if not response.is_success:
            raise DTDHPortalError(f"API xác thực HNUE trả HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise DTDHProtocolError("API xác thực HNUE không trả JSON") from exc
        token = payload.get("Token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token:
            raise DTDHAuthenticationError("API HNUE không trả token đăng nhập")
        self._client.headers["Authorization"] = f"Bearer {token}"
        self._authenticated = True

    def fetch_recent_public_notices(
        self,
        *,
        lookback_days: int = 30,
        now: datetime | None = None,
    ) -> list[PortalNoticeCandidate]:
        if not self._authenticated:
            self.authenticate()
        reference = now or datetime.utcnow()
        threshold = reference - timedelta(days=lookback_days)
        notices: list[PortalNoticeCandidate] = []
        seen_ids: set[str] = set()
        # The current portal is paginated. Stop as soon as the page reaches the
        # requested time window; the hard cap also protects against a broken API
        # returning the same page forever.
        for current_page in range(1, 51):
            try:
                response = self._client.get(
                    "guest/GetTinTucHienThi",
                    params={"maNhomTin": 0, "nhomTin": 0, "currPage": current_page},
                )
            except httpx.HTTPError as exc:
                raise DTDHPortalError("Không kết nối được API thông báo HNUE") from exc
            if not response.is_success:
                raise DTDHPortalError(f"API thông báo HNUE trả HTTP {response.status_code}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise DTDHProtocolError("API thông báo HNUE không trả JSON") from exc
            rows = payload.get("tbTinTuc") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise DTDHProtocolError("API thông báo HNUE thiếu danh sách tbTinTuc")
            if not rows:
                break

            page_dates: list[datetime] = []
            new_ids_on_page = 0
            for raw in rows:
                if not isinstance(raw, dict):
                    continue
                try:
                    published_at = _portal_datetime(raw.get("UpdateDate"))
                except DTDHProtocolError:
                    continue
                page_dates.append(published_at)
                external_id = str(raw.get("MaTin") or "").strip()
                if not external_id or external_id in seen_ids:
                    continue
                seen_ids.add(external_id)
                new_ids_on_page += 1
                if published_at < threshold:
                    continue
                title = " ".join(str(raw.get("TieuDe") or "").split())
                if not title:
                    continue
                body_text, links = html_to_text_and_links(raw.get("NoiDung"))
                description, description_links = html_to_text_and_links(raw.get("MoTa"))
                links = list(dict.fromkeys([*description_links, *links]))[:30]
                summary_source = description or body_text
                summary = summary_source[:277].rstrip() + ("…" if len(summary_source) > 277 else "")
                category_id = str(raw.get("MaNhomTin") or "").strip()
                numeric_category = int(category_id) if category_id.isdigit() else None
                source_url = urljoin(self._web_base_url, f"{category_id}/{external_id}")
                canonical = {
                    "external_id": external_id,
                    "title": title,
                    "category": raw.get("TenNhomTin"),
                    "published_at": published_at.isoformat(),
                    "body_text": body_text,
                    "links": links,
                }
                notices.append(PortalNoticeCandidate(
                    source="DTDH_PUBLIC",
                    external_id=external_id,
                    category=str(raw.get("TenNhomTin") or "").strip() or None,
                    title=title,
                    summary=summary,
                    body_text=body_text[:50_000],
                    source_url=source_url,
                    links=links,
                    published_at=published_at,
                    category_id=numeric_category,
                    payload_hash=hashlib.sha256(
                        json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                ))
            if not new_ids_on_page or (page_dates and min(page_dates) < threshold):
                break
        return sorted(notices, key=lambda row: row.published_at, reverse=True)
