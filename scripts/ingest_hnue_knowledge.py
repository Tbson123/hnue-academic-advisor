"""Download public HNUE knowledge, retain sources, convert to Markdown and SQLite.

No credentials, Gemini calls or writes to the application's database. Re-run with
--offline to import manual/<asset-id>.<extension> and reconvert cached sources.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify

API = "https://uisapi.hnue.edu.vn/api/guest/GetTinTucHienThi"
WEB = "https://dtdh.hnue.edu.vn/"
CATEGORIES = {1013: "Quy chế, quy định", 1014: "Học phí - Học bổng", 1018: "Văn bản - Biểu mẫu (đơn)"}
ROOT = Path(__file__).resolve().parents[1] / "data/hnue_knowledge"
LIMIT = 80 * 1024 * 1024
EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".zip", ".rar", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
PUBLIC_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com", "datafiles.chinhphu.vn"}
CONVERTER_VERSION = "4-page-review-overrides"
COMPATIBLE_CONVERTERS = {CONVERTER_VERSION, "3-cache-and-ocr-state"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    # A stopped process must leave the previous complete manifest readable.
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2))


def atomic_write(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_asset_url(url: str) -> str:
    """Identify a Drive file by its file id, retaining original links separately."""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return url
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or port not in {None, 80, 443}:
        return url
    if parsed.hostname not in {"drive.google.com", "docs.google.com"}:
        return url
    match = re.fullmatch(r"/(?:file|document)/d/([A-Za-z0-9_-]+)(?:/.*)?", parsed.path)
    file_id = match[1] if match else None
    if not file_id and parsed.path in {"/uc", "/open"}:
        values = parse_qs(parsed.query).get("id", [])
        if len(values) == 1 and re.fullmatch(r"[A-Za-z0-9_-]+", values[0]):
            file_id = values[0]
    return f"https://drive.google.com/file/d/{file_id}/view" if file_id else url


def merge_asset(assets: dict, asset: dict) -> dict:
    existing = assets.get(asset["id"])
    if existing is None:
        assets[asset["id"]] = asset
        return asset
    for field in ("article_ids", "source_urls", "legacy_ids", "folder_parent_ids"):
        existing[field] = sorted(set(existing.get(field, [])) | set(asset.get(field, [])))
    return existing


def allowed(url: str) -> bool:
    p = urlsplit(url)
    host = (p.hostname or "").lower()
    return p.scheme in {"http", "https"} and not p.username and not p.password and p.port in {None, 80, 443} and (host == "hnue.edu.vn" or host.endswith(".hnue.edu.vn") or host in PUBLIC_HOSTS)


def get_bytes(url: str) -> tuple[bytes, str, str]:
    # Check every redirect; never send credentials to attachment destinations.
    with httpx.Client(timeout=35, follow_redirects=False, trust_env=False,
                      headers={"User-Agent": "HNUE-Academic-Advisor/1.0 public-document-archive"}) as client:
        for _ in range(6):
            if not allowed(url):
                raise ValueError("Liên kết ngoài miền nguồn đã nhận diện; cần tải thủ công")
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                content = bytearray()
                for block in response.iter_bytes():
                    content.extend(block)
                    if len(content) > LIMIT:
                        raise ValueError("Tệp vượt giới hạn 80 MB")
                return bytes(content), response.headers.get("content-type", ""), url
    raise ValueError("Quá nhiều chuyển hướng")


def discover(root: Path) -> dict:
    articles = {}
    coverage = []
    # Global listing catches pinned articles omitted by category listing.
    for category in [0, *CATEGORIES]:
        seen = set()
        page, last = 1, 1
        info = {"category": category, "pages": [], "complete": False}
        while page <= last and page <= 100:
            try:
                body, _, _ = get_bytes(f"{API}?maNhomTin={category}&nhomTin=0&currPage={page}")
                payload = json.loads(body)
                rows = payload["tbTinTuc"]
                if not isinstance(rows, list):
                    raise ValueError("tbTinTuc không phải danh sách")
                pagination = json.dumps(payload.get("obj2", []), ensure_ascii=False)
                last = max(last, *[int(n) for n in re.findall(r"page=(\d+)", pagination)], page)
                ids = {str(r["MaTin"]) for r in rows}
                info["pages"].append({"page": page, "count": len(rows), "last_page": last})
                for row in rows:
                    if int(row.get("MaNhomTin") or 0) in CATEGORIES:
                        articles[str(row["MaTin"])] = row
                # Repeated pages before advertised end are explicitly incomplete.
                if page > 1 and ids and ids <= seen:
                    info["error"] = "API lặp lại toàn bộ ID trước khi hết phân trang"
                    break
                seen |= ids
                print(f"Danh mục {category}: trang {page}/{last}, {len(rows)} bài", flush=True)
                if not ids and (page > 1 or last > page):
                    info["error"] = "API trả trang trống trước hoặc tại cuối phân trang đã công bố"
                    break
                if page == last:
                    info["complete"] = True
                page += 1
            except Exception as exc:
                info["error"] = type(exc).__name__ + ": " + str(exc)[:250]
                break
        coverage.append(info)
    result = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "coverage": coverage,
              "articles": list(articles.values())}
    if not articles:
        raise RuntimeError("Không thu được bài viết; giữ nguyên kho cũ")
    # Immutable run snapshot plus current manifest. Only selected public categories.
    write_json(root / "sources" / f"snapshot-{digest(json.dumps(result, sort_keys=True).encode())[:16]}.json", result)
    write_json(root / "sources/articles.json", result)
    return result


def enumerate_assets(articles: list[dict]) -> tuple[dict, dict]:
    assets, bodies = {}, {}
    for row in articles:
        article_id = str(row["MaTin"])
        source = f"{WEB}{row['MaNhomTin']}/{article_id}"
        soup = BeautifulSoup((row.get("MoTa") or "") + "\n" + (row.get("NoiDung") or ""), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        for tag in soup.find_all(["a", "img", "iframe", "embed", "object"]):
            attr = "href" if tag.name == "a" else "data" if tag.name == "object" else "src"
            raw = (tag.get(attr) or "").strip()
            if not raw or raw.startswith(("mailto:", "tel:", "#", "javascript:")):
                continue
            url = raw if raw.startswith("data:") else urljoin(source, raw.replace("\\", "/"))
            embedded = url.startswith("data:image/")
            if url.startswith("data:") and not embedded:
                continue
            extension = Path(unquote(urlsplit(url).path)).suffix.lower() if not embedded else ""
            # Keep ordinary hyperlinks in Markdown; attachments/viewers are queued.
            attachment = embedded or tag.name != "a" or extension in EXTENSIONS or any(s in url.lower() for s in ("/uploads/", "drive.google.com", "download", "docs.google.com"))
            if not attachment:
                tag[attr] = url
                continue
            original_url = url
            url = url if embedded else canonical_asset_url(url)
            identity = digest(url.encode())[:20]
            merge_asset(assets, {"id": identity, "url": None if embedded else url, "embedded": embedded,
                    "data_uri": url if embedded else None, "label": tag.get_text(" ", strip=True) or tag.get("alt") or "Tài liệu/ảnh",
                    "article_ids": [article_id], "extension": extension, "status": "PENDING",
                    "source_urls": [] if embedded else [original_url],
                    "legacy_ids": [digest(original_url.encode())[:20]] if original_url != url else []})
            tag[attr] = f"../originals/{identity}" if embedded else original_url
            if tag.name in {"iframe", "embed", "object"}:
                tag.replace_with(soup.new_string(f"\nTài liệu đính kèm: {url}\n"))
        bodies[article_id] = markdownify(str(soup), heading_style="ATX", strip=["script", "style"])
    return assets, bodies


def expand_folders(assets: dict, root: Path, offline: bool) -> None:
    for asset in list(assets.values()):
        if not asset.get("url") or "drive.google.com/drive/folders/" not in asset["url"]:
            continue
        cache = root / "sources" / ("folder-" + asset["id"] + ".json")
        try:
            if cache.exists():
                children = json.loads(cache.read_text())
            elif offline:
                continue
            else:
                code = "import gdown,json,sys; rows=gdown.download_folder(url=sys.argv[1],quiet=True,use_cookies=False,skip_download=True); print(json.dumps([dict(id=r.id,path=r.path) for r in rows]))"
                result = subprocess.run([sys.executable, "-c", code, asset["url"]], capture_output=True, timeout=90, check=True)
                children = json.loads(result.stdout)
                write_json(cache, children)
            asset["folder_children"] = []
            for child in children:
                url = f"https://drive.google.com/file/d/{child['id']}/view"
                identity = digest(url.encode())[:20]
                asset["folder_children"].append(identity)
                merge_asset(assets, dict(
                        id=identity, url=url, embedded=False, label=child["path"],
                        article_ids=list(asset["article_ids"]),
                        folder_parent_ids=[asset["id"]],
                        source_urls=[url], legacy_ids=[],
                        extension=Path(child["path"]).suffix.lower(), status="PENDING",
                    ))
        except Exception as exc:
            asset["folder_error"] = type(exc).__name__ + ": không đọc hết được thư mục Drive"


def identify(data: bytes, extension: str) -> str:
    if data.startswith(b"%PDF"):
        return ".pdf"
    if data.startswith(b"PK\x03\x04"):
        import io
        import zipfile
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
        return ".docx" if "word/document.xml" in names else ".xlsx" if "xl/workbook.xml" in names else ".zip"
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
        return extension if extension in {".doc", ".xls"} else ".doc"
    if data.startswith(b"Rar!"):
        return ".rar"
    raise ValueError("Phản hồi không phải định dạng tài liệu hỗ trợ (có thể trang HTML/lỗi đăng nhập)")


def download_asset(asset: dict, root: Path, offline: bool) -> dict:
    a = dict(asset)
    if "folder_children" in a:
        return dict(a, status="FOLDER_LISTED")
    try:
        ids = {a["id"], *a.get("legacy_ids", [])}
        manual = sorted({p for identity in ids for p in (root / "manual").glob(identity + ".*") if p.is_file()})
        cached = sorted({p for identity in ids for p in (root / "originals").glob(identity + ".*") if p.is_file()})
        if len(manual) > 1:
            raise ValueError("Có nhiều file manual cho cùng nguồn; chỉ giữ một bản: " + ", ".join(p.name for p in manual))
        if manual:
            if manual[0].stat().st_size > LIMIT:
                raise ValueError("Tệp vượt giới hạn 80 MB")
            data = manual[0].read_bytes()
            ext = identify(data, manual[0].suffix.lower())
            a["acquisition"] = "MANUAL"
        elif cached:
            if any(p.stat().st_size > LIMIT for p in cached):
                raise ValueError("Tệp vượt giới hạn 80 MB")
            if len({digest(p.read_bytes()) for p in cached}) > 1:
                raise ValueError("Các bản cache cùng nguồn có nội dung khác nhau; chọn bản đúng qua manual")
            data = cached[0].read_bytes()
            ext = identify(data, cached[0].suffix.lower())
            a["acquisition"] = "CACHE"
        elif a["embedded"]:
            header, encoded = a["data_uri"].split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("Ảnh nhúng không dùng base64")
            if len(encoded) > 4 * ((LIMIT + 2) // 3):
                raise ValueError("Ảnh nhúng vượt giới hạn trước khi giải mã")
            data = base64.b64decode(encoded, validate=True)
            ext = identify(data, "")
            a["acquisition"] = "EMBEDDED"
        elif offline:
            a["error_kind"] = "MISSING_LOCAL"
            raise ValueError("Chưa có file local; cần tải thủ công hoặc chạy lại có mạng")
        else:
            download_url = a["url"]
            match = re.search(r"https://(?:drive|docs)\.google\.com/(?:file|document)/d/([A-Za-z0-9_-]+)", download_url)
            if match:
                download_url = f"https://drive.usercontent.google.com/download?id={match[1]}&export=download"
            data, _, final = get_bytes(download_url)
            a["resolved_url"] = final
            ext = identify(data, a["extension"])
            a["acquisition"] = "HTTP"
        if len(data) > LIMIT:
            raise ValueError("Tệp vượt giới hạn 80 MB")
        path = root / "originals" / (a["id"] + ext)
        if not manual and cached:
            path = cached[0]  # Reuse legacy filenames after URL canonicalization.
        elif not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        a.update(status="DOWNLOADED", path=str(path.relative_to(root)), checksum=digest(data), extension=ext, size=len(data))
    except Exception as exc:
        for field in ("path", "checksum", "size", "conversion_status", "warning"):
            a.pop(field, None)
        a.update(status="DOWNLOAD_FAILED", error=type(exc).__name__ + ": " + str(exc)[:350])
    a.pop("data_uri", None)
    return a


def restore_offline_failure_evidence(root: Path, assets: list[dict]) -> None:
    """Keep the last independently checked HTTP failure on an offline refresh.

    ``download_asset`` cannot make a network assertion while offline: its useful
    error is only that no local copy exists.  A prior HTTP result is more precise,
    but is accepted only when its stable asset id *and* source URL still match the
    current discovery manifest.  This prevents a stale error from being attached
    to a changed link.
    """
    evidence_path = root / "failure-recheck.json"
    if not evidence_path.exists():
        return
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    exact = {
        item.get("id"): item
        for item in evidence
        if isinstance(item, dict) and item.get("id") and item.get("url") and item.get("error")
    } if isinstance(evidence, list) else {}
    for asset in assets:
        if asset.get("status") != "DOWNLOAD_FAILED" or not (
            asset.get("error_kind") == "MISSING_LOCAL" or "Chưa có file local" in asset.get("error", "")
        ):
            continue
        checked = exact.get(asset.get("id"))
        if checked and checked["url"] == asset.get("url"):
            asset["error"] = checked["error"]


def ocr_image(path: Path) -> str:
    if not shutil.which("tesseract"):
        raise ValueError("Thiếu Tesseract OCR tiếng Việt")
    result = subprocess.run(["tesseract", str(path), "stdout", "-l", "vie+eng"], capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError("Tesseract không đọc được ảnh hoặc thiếu ngôn ngữ vie+eng")
    return result.stdout.decode("utf-8", errors="replace").strip()


def appears_visually_sparse(path: Path) -> bool:
    """Flag a nearly empty render as a review signal, never a blank-page verdict."""
    try:
        from PIL import Image
        with Image.open(path).convert("L") as image:
            pixels = list(image.get_flattened_data())
        return bool(pixels) and sum(pixel < 220 for pixel in pixels) / len(pixels) < 0.0005
    except Exception:
        return False


def reviewed_blank_page(path: Path, page_number: int) -> str | None:
    """Return an explicit checksum-bound visual-review note for one PDF page."""
    review_path = path.parent.parent / "page_reviews" / (digest(path.read_bytes()) + ".json")
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
        page = review.get("pages", {}).get(str(page_number), {})
        if review.get("source_checksum") == digest(path.read_bytes()) and page.get("classification") == "BLANK_PAGE":
            return str(page.get("review_note") or "đã review trực quan là trang trắng")
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return None


def configure_local_tools(root: Path) -> None:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    tools = root / "tools/runtime/usr"
    if tools.exists():
        os.environ["PATH"] = str(tools / "bin") + os.pathsep + os.environ.get("PATH", "")
        os.environ["LD_LIBRARY_PATH"] = str(tools / "lib/x86_64-linux-gnu") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["TESSDATA_PREFIX"] = str(tools / "share/tesseract-ocr/5/tessdata")
        os.environ["ANTIWORDHOME"] = str(tools / "share/antiword")


def transcription_checksum(path: Path) -> str | None:
    """Return the checksum of an optional human correction for this source file."""
    transcription = path.parent.parent / "transcriptions" / (digest(path.read_bytes()) + ".md")
    return digest(transcription.read_bytes()) if transcription.exists() else None


def page_review_checksum(path: Path) -> str | None:
    review = path.parent.parent / "page_reviews" / (digest(path.read_bytes()) + ".json")
    return digest(review.read_bytes()) if review.exists() else None


def convert_file(path: Path) -> tuple[str, str]:
    transcription = path.parent.parent / "transcriptions" / (digest(path.read_bytes()) + ".md")
    if transcription.exists():
        return transcription.read_text(encoding="utf-8"), "Bản chép từ ảnh gốc, gắn checksum; cần rà soát ngữ nghĩa trong bài"
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        if len(reader.pages) > 500:
            raise ValueError("PDF trên 500 trang cần xử lý riêng")
        pages, issues = [], []
        for index, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text(extraction_mode="layout").strip()
            except Exception:
                # A valid image-only PDF can have no /Contents stream at all.
                # Treat it as an OCR candidate rather than failing the whole file.
                text = ""
            # Scanned PDFs may contain an old, badly recognized text layer.
            # Re-OCR large page images even when that layer contains many chars.
            try:
                scanned = any(image.image.width > 600 and image.image.height > 600 for image in page.images)
            except Exception:
                scanned = True
                issues.append(f"Trang {index}: không kiểm tra được ảnh nhúng; thử OCR toàn trang")
            if scanned or len(re.sub(r"\W", "", text)) < 40:
                native_text = text
                try:
                    with tempfile.TemporaryDirectory() as temp:
                        prefix = str(Path(temp) / "page")
                        subprocess.run(["pdftoppm", "-f", str(index), "-l", str(index), "-singlefile", "-r", "180", "-png", str(path), prefix], check=True, capture_output=True, timeout=90)
                        text = ocr_image(Path(prefix + ".png"))
                        if text.strip():
                            issues.append(f"Trang {index}: OCR cần rà soát")
                        else:
                            rendered = Path(prefix + ".png")
                            review_note = reviewed_blank_page(path, index)
                            if review_note:
                                issues.append(f"Trang {index}: BLANK_PAGE đã review trực quan, {review_note}")
                                text = f"[BLANK_PAGE: {review_note}]"
                            elif appears_visually_sparse(rendered):
                                issues.append(f"Trang {index}: POSSIBLY_BLANK theo render thưa, chưa review; cần OCR")
                                text = "[NEEDS_OCR: trang có thể gần như trống nhưng chưa được review; xem trang gốc]"
                            else:
                                issues.append(f"Trang {index}: OCR không có nội dung, cần OCR")
                                text = "[NEEDS_OCR: OCR không nhận được nội dung; xem trang gốc]"
                except Exception:
                    issues.append(f"Trang {index}: chưa trích xuất được, cần OCR")
                    text = native_text + "\n\n[NEEDS_OCR: xem trang gốc]"
            pages.append(f"## Trang {index}\n\n{text}")
        return "\n\n".join(pages), "; ".join(issues)
    if ext == ".docx":
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        doc = Document(path)
        chunks = []
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                style = block.style.name if block.style else ""
                prefix = "#" * int(style[-1]) + " " if re.fullmatch(r"Heading [1-6]", style) else ""
                chunks.append(prefix + block.text)
            elif isinstance(block, Table):
                rows = [[cell.text.replace("|", "\\|").replace("\n", "<br>") for cell in row.cells] for row in block.rows]
                if rows:
                    chunks.append("\n".join(["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |", *["| " + " | ".join(r) + " |" for r in rows[1:]]]))
        issue = "DOCX: số trang không cố định; cần đối chiếu bố cục và đối tượng nhúng"
        return "\n\n".join(chunks), issue
    if ext == ".doc" and shutil.which("antiword"):
        result = subprocess.run(["antiword", str(path)], capture_output=True, timeout=60, check=True)
        return result.stdout.decode("utf-8", errors="replace"), "DOC legacy: cần đối chiếu bảng/bố cục"
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return ocr_image(path), "OCR ảnh: cần rà soát với bản gốc"
    raise ValueError(f"Chưa có bộ chuyển {ext}; giữ file gốc để xử lý tiếp")


def save_record(db, record: dict) -> None:
    columns = list(record)
    db.execute(f"INSERT OR REPLACE INTO documents ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", list(record.values()))


def build_store(root: Path, snapshot: dict, bodies: dict, assets: list[dict]) -> None:
    db = sqlite3.connect(root / "knowledge.sqlite3")
    db.execute("""CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL,
        category TEXT, source_url TEXT, article_ids TEXT, published_at TEXT,
        effective_from TEXT, verification_status TEXT NOT NULL DEFAULT 'NEEDS_REVIEW',
        conversion_status TEXT, markdown TEXT, markdown_path TEXT,
        original_path TEXT, checksum TEXT, warnings TEXT, imported_at TEXT)""")
    columns = {r[1] for r in db.execute("PRAGMA table_info(documents)")}
    if "converter_version" not in columns:
        db.execute("ALTER TABLE documents ADD COLUMN converter_version TEXT")
    if "transcription_checksum" not in columns:
        db.execute("ALTER TABLE documents ADD COLUMN transcription_checksum TEXT")
    if "page_review_checksum" not in columns:
        db.execute("ALTER TABLE documents ADD COLUMN page_review_checksum TEXT")
    if "source_urls" not in columns:
        db.execute("ALTER TABLE documents ADD COLUMN source_urls TEXT")
    db.execute("""CREATE TABLE IF NOT EXISTS document_aliases (
        alias_id TEXT PRIMARY KEY, canonical_id TEXT NOT NULL, previous_record TEXT NOT NULL)""")
    now = datetime.now(timezone.utc).isoformat()
    by_id = {str(r["MaTin"]): r for r in snapshot["articles"]}
    for aid, row in by_id.items():
        related = [a for a in assets if aid in a["article_ids"]]
        md = f"# {row['TieuDe']}\n\nNguồn: {WEB}{row['MaNhomTin']}/{aid}\n\nNgày cập nhật nguồn: {row.get('UpdateDate', '')}\n\n" + bodies[aid]
        for a in related:
            if a.get("path"):
                md = md.replace(f"../originals/{a['id']}", "../" + a["path"])
        md += "\n\n## Tệp và ảnh đi kèm\n\n" + "\n".join(f"- {a['id']}: {a['status']} — {a.get('path') or a.get('url')}" for a in related)
        path = root / "markdown" / f"article-{aid}.md"
        atomic_write(path, md)
        save_record(db, dict(id="article-"+aid, kind="ARTICLE", title=row["TieuDe"], category=CATEGORIES[int(row["MaNhomTin"])], source_url=f"{WEB}{row['MaNhomTin']}/{aid}", article_ids=json.dumps([aid]), published_at=row.get("UpdateDate"), effective_from=None, verification_status="NEEDS_REVIEW", conversion_status="EXTRACTED", markdown=md, markdown_path=str(path.relative_to(root)), original_path="sources/articles.json", checksum=digest(md.encode()), warnings="Ngày cập nhật không phải ngày hiệu lực; kiểm tra trạng thái tệp đi kèm", imported_at=now))
    db.commit()
    conversion_pool = ThreadPoolExecutor(max_workers=3)
    conversions = {}
    previous_rows = {}
    conversion_fingerprints = {}
    page_review_fingerprints = {}
    for asset in assets:
        if not asset.get("path"):
            continue
        cache_fingerprint = transcription_checksum(root / asset["path"])
        conversion_fingerprints[asset["id"]] = cache_fingerprint
        page_review_fingerprint = page_review_checksum(root / asset["path"])
        page_review_fingerprints[asset["id"]] = page_review_fingerprint
        previous = None
        for identity in [asset["id"], *asset.get("legacy_ids", [])]:
            candidate = db.execute("SELECT markdown,warnings,checksum,conversion_status,converter_version,transcription_checksum,page_review_checksum FROM documents WHERE id=?", (identity,)).fetchone()
            if (candidate and candidate[2] == asset.get("checksum") and candidate[3] == "EXTRACTED"
                    and candidate[4] in {CONVERTER_VERSION, *COMPATIBLE_CONVERTERS}
                    and candidate[5] == cache_fingerprint and candidate[6] == page_review_fingerprint
                    and ("[BLANK_PAGE:" not in candidate[0] or page_review_fingerprint)):
                previous = candidate
                break
        if previous:
            previous_rows[asset["id"]] = previous
        else:
            conversions[asset["id"]] = conversion_pool.submit(convert_file, root / asset["path"])
    for index, asset in enumerate(assets, 1):
        md, warning, state = "", asset.get("error", ""), asset["status"]
        if asset.get("path"):
            try:
                previous = previous_rows.get(asset["id"])
                if previous:
                    md, warning = previous[:2]
                else:
                    md, warning = conversions[asset["id"]].result()
                state = "NEEDS_OCR" if "NEEDS_OCR" in md else "EXTRACTED" if md.strip() else "EMPTY"
            except Exception as exc:
                state, warning = "CONVERSION_FAILED", str(exc)[:350]
        asset.update(conversion_status=state, warning=warning)
        md_path = ""
        markdown_file = root / "markdown" / f"{asset['id']}.md"
        if md:
            md_path = f"markdown/{asset['id']}.md"
            atomic_write(markdown_file, md)
        elif markdown_file.exists():
            # Generated Markdown must describe this conversion run, not a prior
            # successful conversion whose current database record is empty/failed.
            markdown_file.unlink()
        first = by_id[asset["article_ids"][0]]
        save_record(db, dict(id=asset["id"], kind="EMBEDDED_IMAGE" if asset["embedded"] else "ATTACHMENT", title=asset["label"], category=CATEGORIES[int(first["MaNhomTin"])], source_url=asset.get("url") or f"{WEB}{first['MaNhomTin']}/{first['MaTin']}", article_ids=json.dumps(sorted(set(asset["article_ids"]))), published_at=None, effective_from=None, verification_status="NEEDS_REVIEW", conversion_status=state, markdown=md, markdown_path=md_path, original_path=asset.get("path"), checksum=asset.get("checksum"), warnings=warning, imported_at=now))
        db.execute("UPDATE documents SET converter_version=?, transcription_checksum=?, page_review_checksum=? WHERE id=?", (CONVERTER_VERSION, conversion_fingerprints.get(asset["id"]), page_review_fingerprints.get(asset["id"]), asset["id"]))
        db.execute("UPDATE documents SET source_urls=? WHERE id=?", (json.dumps(asset.get("source_urls", []), ensure_ascii=False), asset["id"]))
        # Retire only proven URL aliases, retaining the complete old row for
        # recovery. Originals and old Markdown files are never deleted here.
        for alias in asset.get("legacy_ids", []):
            if alias == asset["id"]:
                continue
            cursor = db.execute("SELECT * FROM documents WHERE id=?", (alias,))
            row = cursor.fetchone()
            if row is None:
                continue
            saved = dict(zip([c[0] for c in cursor.description], row))
            if canonical_asset_url(saved.get("source_url") or "") != asset.get("url"):
                continue
            # Do not retire a valid prior conversion on a failed acquisition.
            if asset["status"] != "DOWNLOADED":
                continue
            db.execute("INSERT OR REPLACE INTO document_aliases VALUES (?,?,?)",
                       (alias, asset["id"], json.dumps(saved, ensure_ascii=False)))
            db.execute("DELETE FROM documents WHERE id=?", (alias,))
        db.commit()
        if index % 10 == 0:
            print(f"Chuyển đổi {index}/{len(assets)}", flush=True)
    conversion_pool.shutdown()
    db.close()


def hydrate_asset_conversion_statuses(root: Path, assets: list[dict]) -> None:
    """Recover only evidence that still matches the current files and converter."""
    database = root / "knowledge.sqlite3"
    if not database.exists():
        for asset in assets:
            asset["conversion_status"] = "PENDING" if asset["status"] == "DOWNLOADED" else asset["status"]
        return
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        for asset in assets:
            asset["conversion_status"] = asset["status"]
            asset["warning"] = asset.get("error", "")
            if asset["status"] != "DOWNLOADED":
                continue
            asset["conversion_status"] = "PENDING"
            asset["warning"] = "Chưa có kết quả chuyển đổi khớp file và cấu hình hiện tại; chạy lại --offline"
            row = db.execute("SELECT * FROM documents WHERE id=?", (asset["id"],)).fetchone()
            if not row or not asset.get("checksum") or not asset.get("path"):
                continue
            if (row["checksum"] != asset["checksum"] or row["original_path"] != asset["path"]
                    or canonical_asset_url(row["source_url"] or "") != canonical_asset_url(asset.get("url") or row["source_url"] or "")
                    or row["converter_version"] not in {CONVERTER_VERSION, *COMPATIBLE_CONVERTERS}):
                continue
            original = root / asset["path"]
            try:
                if (digest(original.read_bytes()) != asset["checksum"]
                        or row["transcription_checksum"] != transcription_checksum(original)
                        or row["page_review_checksum"] != page_review_checksum(original)):
                    continue
                if row["conversion_status"] in {"EXTRACTED", "NEEDS_OCR"}:
                    if not row["markdown_path"] or (root / row["markdown_path"]).read_text(encoding="utf-8") != row["markdown"]:
                        continue
                    if "[BLANK_PAGE:" in row["markdown"] and not row["page_review_checksum"]:
                        continue
            except OSError:
                continue
            asset["conversion_status"], asset["warning"] = row["conversion_status"], row["warnings"]
    finally:
        db.close()


def report(root: Path, snapshot: dict, assets: list[dict]) -> None:
    hydrate_asset_conversion_statuses(root, assets)
    counts = dict(Counter(a.get("conversion_status", a["status"]) for a in assets))
    downloaded = [a for a in assets if a["status"] == "DOWNLOADED"]
    fully_converted = [a for a in downloaded if a.get("conversion_status") == "EXTRACTED"]
    incomplete_conversion = [a for a in downloaded if a.get("conversion_status") != "EXTRACTED"]
    summary = {
        "articles": len(snapshot["articles"]),
        "categories": dict(Counter(CATEGORIES[int(r["MaNhomTin"])] for r in snapshot["articles"])),
        "assets": len(assets),
        "folders_listed": sum(a["status"] == "FOLDER_LISTED" for a in assets),
        "downloaded": len(downloaded),
        "failed_downloads": sum(a["status"] == "DOWNLOAD_FAILED" for a in assets),
        "fully_converted": len(fully_converted),
        "incomplete_conversion": len(incomplete_conversion),
        "conversion": counts,
        "coverage": snapshot["coverage"],
    }
    write_json(root / "report.json", summary)
    write_json(root / "assets.json", assets)
    lines = ["# Báo cáo nhập tài liệu HNUE", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", "", "Database: `knowledge.sqlite3`; mọi tài liệu đều NEEDS_REVIEW, chưa xác minh hiệu lực.", "", f"Đã chuyển đổi đầy đủ `{len(fully_converted)}/{len(downloaded)}` tệp đã tải. `{len(incomplete_conversion)}` tệp còn chuyển đổi một phần hoặc lỗi; không coi Markdown có placeholder OCR là hoàn tất.", "", "[Mục lục tệp đã tải và Markdown](INDEX.md)", "", "## Cần tải thủ công", "", f"Thư mục đích đầy đủ: `{root / 'manual'}`. Tải từ link dưới hoặc mở bài gốc, lưu bằng đúng tên mã và phần mở rộng thật, rồi chạy lại với `--offline`.", "", "Một số URL biểu mẫu cũ trả 404; thư mục Drive của trường có các mẫu cùng mục đích đã tải được (xem INDEX). Không cần tải lại các bản Drive đó; chưa xác minh chúng có giống phiên bản ở URL cũ hay không.", ""]
    articles = {str(r["MaTin"]): r for r in snapshot["articles"]}
    for a in assets:
        if a["status"] == "DOWNLOAD_FAILED":
            row = articles[a["article_ids"][0]]
            manual_path = root / "manual" / f"{a['id']}{a['extension'] or '.pdf'}"
            lines += [f"### {a['id']} — {a['label']}", f"- Bài: [{row['TieuDe']}]({WEB}{row['MaNhomTin']}/{row['MaTin']})", f"- Tệp: {a.get('url')}", f"- Lưu: `{manual_path}` (giữ đúng phần mở rộng thực tế)", f"- Lỗi đã kiểm tra: {a.get('error')}", ""]
    lines += ["## Đã tải nhưng cần xử lý chuyển đổi", ""]
    for a in assets:
        if a["status"] == "DOWNLOADED" and a.get("conversion_status") != "EXTRACTED":
            lines += [f"- `{a['path']}` — {a.get('conversion_status')}: {a.get('warning')}"]
    atomic_write(root / "REPORT.md", "\n".join(lines) + "\n")
    index = ["# Mục lục kho HNUE", "", "## Bài viết", ""]
    for row in snapshot["articles"]:
        index.append(f"- [{row['TieuDe']}](markdown/article-{row['MaTin']}.md)")
    index += ["", "## Tệp và ảnh", ""]
    for a in assets:
        if a.get("path"):
            row = articles[a["article_ids"][0]]
            name = a["label"] if a["label"] != "Tài liệu/ảnh" else row["TieuDe"]
            md_link = f" · [Markdown](markdown/{a['id']}.md)" if a.get("conversion_status") in {"EXTRACTED", "NEEDS_OCR"} and (root / "markdown" / (a["id"] + ".md")).exists() else ""
            index.append(f"- [{name}]({a['path']}){md_link} · {a.get('conversion_status')}")
    atomic_write(root / "INDEX.md", "\n".join(index) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cached", action="store_true", help="Dùng danh sách bài đã lưu, vẫn tải file còn thiếu")
    parser.add_argument("--discover-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    configure_local_tools(root)
    for folder in ["sources", "originals", "markdown", "manual", "page_reviews"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    snapshot = json.loads((root / "sources/articles.json").read_text()) if args.offline or args.cached else discover(root)
    assets, bodies = enumerate_assets(snapshot["articles"])
    expand_folders(assets, root, args.offline)
    print(f"Phát hiện {len(snapshot['articles'])} bài, {len(assets)} tệp/ảnh", flush=True)
    if args.discover_only:
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(lambda a: download_asset(a, root, args.offline), assets.values()))
    if args.offline:
        restore_offline_failure_evidence(root, downloaded)
    if args.offline and (root / "assets.json").exists():
        previous = {a["id"]: a for a in json.loads((root / "assets.json").read_text())}
        for a in downloaded:
            if (a["status"] == "DOWNLOAD_FAILED" and not a.get("error")
                    and previous.get(a["id"], {}).get("error")):
                a["error"] = previous[a["id"]]["error"]
    write_json(root / "assets.json", downloaded)
    print(f"Đã tải {sum(a['status']=='DOWNLOADED' for a in downloaded)}/{len(downloaded)} tệp/ảnh", flush=True)
    build_store(root, snapshot, bodies, downloaded)
    report(root, snapshot, downloaded)


if __name__ == "__main__":
    main()
