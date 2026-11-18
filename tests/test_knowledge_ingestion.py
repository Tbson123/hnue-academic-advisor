import importlib.util
from pathlib import Path
import sqlite3

import pytest

spec = importlib.util.spec_from_file_location("ingestion", Path(__file__).resolve().parents[1] / "scripts/ingest_hnue_knowledge.py")
ingestion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingestion)


def test_destination_checks():
    assert ingestion.allowed("https://daotao.hnue.edu.vn/Uploads/a.pdf")
    assert ingestion.allowed("https://drive.usercontent.google.com/download?id=abc")
    for url in ["http://127.0.0.1/a", "file:///etc/passwd", "https://hnue.edu.vn.attacker.test/a", "https://user:pass@hnue.edu.vn/a", "http://hnue.edu.vn:8080/a"]:
        assert not ingestion.allowed(url)


def test_html_preserves_links_tables_and_tracks_images():
    rows = [{"MaTin": 1, "MaNhomTin": 1013, "NoiDung": '<h2>Điều 1</h2><script>secret</script><table><tr><th>Mục</th><th>Giá</th></tr><tr><td>A</td><td>100</td></tr></table><a href="/a.docx">Mẫu đơn</a><img src="data:image/png;base64,YQ==">'}]
    assets, bodies = ingestion.enumerate_assets(rows)
    assert len(assets) == 2
    assert "## Điều 1" in bodies["1"]
    assert "100" in bodies["1"] and "secret" not in bodies["1"]
    assert "data:image" not in bodies["1"]
    assert any(a["url"] == "https://dtdh.hnue.edu.vn/a.docx" for a in assets.values())


def test_html_error_is_not_saved_as_pdf():
    with pytest.raises(ValueError):
        ingestion.identify(b"<html>Please sign in</html>", ".pdf")


def test_manual_import_preserves_original_and_database(tmp_path):
    from docx import Document
    for name in ["manual", "originals", "markdown"]:
        (tmp_path / name).mkdir()
    doc = Document()
    doc.add_heading("Mẫu đơn", 1)
    doc.add_paragraph("Nội dung xác minh từ tệp")
    doc.save(tmp_path / "manual/abc.docx")
    asset = dict(id="abc", url="https://hnue.edu.vn/dead.docx", embedded=False, label="Đơn", article_ids=["1"], extension=".docx", status="PENDING")
    downloaded = ingestion.download_asset(asset, tmp_path, True)
    assert downloaded["status"] == "DOWNLOADED"
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Biểu mẫu", "UpdateDate": "2026-01-01"}]}
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [downloaded])
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [downloaded])
    db = sqlite3.connect(tmp_path / "knowledge.sqlite3")
    assert db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
    md, status, effective = db.execute("SELECT markdown,verification_status,effective_from FROM documents WHERE id='abc'").fetchone()
    assert "Nội dung xác minh" in md
    assert status == "NEEDS_REVIEW" and effective is None


def test_repeated_api_page_is_reported_incomplete(tmp_path, monkeypatch):
    import json
    (tmp_path / "sources").mkdir()
    payload = {"tbTinTuc": [{"MaTin": 1, "MaNhomTin": 1013}], "obj2": [{"PhanTrang": '<a href="?page=2">2</a>'}]}
    monkeypatch.setattr(ingestion, "get_bytes", lambda url: (json.dumps(payload).encode(), "application/json", url))
    result = ingestion.discover(tmp_path)
    assert len(result["articles"]) == 1
    assert all(not c["complete"] for c in result["coverage"])


def test_empty_advertised_followup_page_is_reported_incomplete(tmp_path, monkeypatch):
    import json
    (tmp_path / "sources").mkdir()

    def fake_get_bytes(url):
        if "currPage=1" in url:
            payload = {"tbTinTuc": [{"MaTin": 1, "MaNhomTin": 1013}], "obj2": [{"PhanTrang": '<a href="?page=2">2</a>'}]}
        else:
            payload = {"tbTinTuc": [], "obj2": [{"PhanTrang": '<a href="?page=2">2</a>'}]}
        return json.dumps(payload).encode(), "application/json", url

    monkeypatch.setattr(ingestion, "get_bytes", fake_get_bytes)
    result = ingestion.discover(tmp_path)
    assert all(not coverage["complete"] for coverage in result["coverage"])
    assert all("trang trống" in coverage["error"] for coverage in result["coverage"])


def test_empty_first_page_with_more_advertised_pages_is_reported_incomplete(tmp_path, monkeypatch):
    import json
    (tmp_path / "sources").mkdir()

    def fake_get_bytes(url):
        if "maNhomTin=0" in url:
            payload = {"tbTinTuc": [], "obj2": [{"PhanTrang": '<a href="?page=2">2</a>'}]}
        elif "maNhomTin=1013" in url:
            payload = {"tbTinTuc": [{"MaTin": 1, "MaNhomTin": 1013}], "obj2": []}
        else:
            payload = {"tbTinTuc": [], "obj2": []}
        return json.dumps(payload).encode(), "application/json", url

    monkeypatch.setattr(ingestion, "get_bytes", fake_get_bytes)
    result = ingestion.discover(tmp_path)
    assert result["coverage"][0]["complete"] is False
    assert "trang trống" in result["coverage"][0]["error"]


def test_folder_children_merge_direct_and_folder_article_provenance(tmp_path):
    (tmp_path / "sources").mkdir()
    folder_url = "https://drive.google.com/drive/folders/folder-one"
    child_url = "https://drive.google.com/file/d/child-one/view"
    folder_id = ingestion.digest(folder_url.encode())[:20]
    child_id = ingestion.digest(child_url.encode())[:20]
    ingestion.write_json(tmp_path / "sources" / f"folder-{folder_id}.json", [{"id": "child-one", "path": "Mẫu đơn.docx"}])
    assets = {
        folder_id: {"id": folder_id, "url": folder_url, "article_ids": ["1"], "status": "PENDING"},
        child_id: {"id": child_id, "url": child_url, "label": "Liên kết trực tiếp", "article_ids": ["2"], "status": "PENDING"},
    }

    ingestion.expand_folders(assets, tmp_path, offline=True)

    assert assets[child_id]["label"] == "Liên kết trực tiếp"
    assert assets[child_id]["article_ids"] == ["1", "2"]
    assert assets[child_id]["folder_parent_ids"] == [folder_id]


def test_manual_transcription_replaces_cached_conversion(tmp_path):
    from docx import Document
    for name in ["manual", "originals", "markdown", "transcriptions"]:
        (tmp_path / name).mkdir()
    doc = Document()
    doc.add_paragraph("Bản OCR ban đầu")
    doc.save(tmp_path / "manual/abc.docx")
    asset = dict(id="abc", url="https://hnue.edu.vn/dead.docx", embedded=False, label="Đơn", article_ids=["1"], extension=".docx", status="PENDING")
    downloaded = ingestion.download_asset(asset, tmp_path, True)
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Biểu mẫu", "UpdateDate": "2026-01-01"}]}
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [downloaded])
    (tmp_path / "transcriptions" / f"{downloaded['checksum']}.md").write_text("Bản chép đã hiệu chỉnh", encoding="utf-8")

    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [downloaded])

    db = sqlite3.connect(tmp_path / "knowledge.sqlite3")
    markdown, saved_transcription_checksum = db.execute("SELECT markdown, transcription_checksum FROM documents WHERE id='abc'").fetchone()
    assert markdown == "Bản chép đã hiệu chỉnh"
    assert saved_transcription_checksum == ingestion.digest("Bản chép đã hiệu chỉnh".encode())


def test_offline_refresh_restores_checked_http_failure(tmp_path):
    asset = {
        "id": "abc", "url": "https://hnue.edu.vn/missing.pdf",
        "status": "DOWNLOAD_FAILED", "error": "ValueError: Chưa có file local",
    }
    ingestion.write_json(tmp_path / "failure-recheck.json", [{
        "id": "abc", "url": "https://hnue.edu.vn/missing.pdf",
        "error": "HTTPStatusError: 404 Not Found",
    }])

    ingestion.restore_offline_failure_evidence(tmp_path, [asset])

    assert asset["error"] == "HTTPStatusError: 404 Not Found"


def test_empty_pdf_ocr_marks_page_needs_ocr(tmp_path, monkeypatch):
    from pypdf import PdfWriter
    pdf = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with pdf.open("wb") as stream:
        writer.write(stream)
    monkeypatch.setattr(ingestion, "ocr_image", lambda _path: "")
    monkeypatch.setattr(ingestion.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingestion, "appears_visually_sparse", lambda _path: True)

    markdown, warning = ingestion.convert_file(pdf)

    assert "[NEEDS_OCR:" in markdown
    assert "POSSIBLY_BLANK" in warning


def test_sparse_render_is_only_a_review_signal(tmp_path):
    from PIL import Image
    blank = tmp_path / "blank.png"
    Image.new("L", (100, 100), 255).save(blank)

    assert ingestion.appears_visually_sparse(blank) is True


def test_reviewed_blank_page_requires_matching_source_checksum(tmp_path):
    originals = tmp_path / "originals"
    originals.mkdir()
    original = originals / "scan.pdf"
    original.write_bytes(b"source bytes")
    review_dir = tmp_path / "page_reviews"
    review_dir.mkdir()
    checksum = ingestion.digest(original.read_bytes())
    ingestion.write_json(review_dir / f"{checksum}.json", {
        "source_checksum": checksum,
        "pages": {"7": {"classification": "BLANK_PAGE", "review_note": "đã xem ảnh gốc"}},
    })

    assert ingestion.reviewed_blank_page(original, 7) == "đã xem ảnh gốc"
    assert ingestion.reviewed_blank_page(original, 6) is None


def test_cached_blank_marker_without_page_review_is_reconverted(tmp_path, monkeypatch):
    for name in ["originals", "markdown"]:
        (tmp_path / name).mkdir()
    original = tmp_path / "originals/abc.png"
    original.write_bytes(b"converter input")
    asset = dict(id="abc", url="https://hnue.edu.vn/abc.png", embedded=False, label="Ảnh", article_ids=["1"], extension=".png", status="DOWNLOADED", path="originals/abc.png", checksum=ingestion.digest(original.read_bytes()))
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Biểu mẫu", "UpdateDate": "2026-01-01"}]}
    monkeypatch.setattr(ingestion, "convert_file", lambda _path: ("[BLANK_PAGE: old heuristic]", "old"))
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [asset])
    monkeypatch.setattr(ingestion, "convert_file", lambda _path: ("[NEEDS_OCR: must be reviewed]", "new"))

    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [asset])

    db = sqlite3.connect(tmp_path / "knowledge.sqlite3")
    assert db.execute("SELECT markdown FROM documents WHERE id='abc'").fetchone()[0] == "[NEEDS_OCR: must be reviewed]"


def test_report_recovers_conversion_fields_after_interrupted_run(tmp_path, monkeypatch):
    for name in ["originals", "markdown"]:
        (tmp_path / name).mkdir()
    original = tmp_path / "originals/abc.png"
    original.write_bytes(b"image")
    asset = dict(id="abc", url="https://hnue.edu.vn/abc.png", embedded=False, label="Ảnh", article_ids=["1"], extension=".png", status="DOWNLOADED", path="originals/abc.png", checksum=ingestion.digest(original.read_bytes()))
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Biểu mẫu", "UpdateDate": "2026-01-01"}], "coverage": []}
    monkeypatch.setattr(ingestion, "convert_file", lambda _path: ("Nội dung đã trích xuất", ""))
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [asset])
    interrupted_asset = {key: value for key, value in asset.items() if key not in {"conversion_status", "warning"}}

    ingestion.report(tmp_path, snapshot, [interrupted_asset])

    assert interrupted_asset["conversion_status"] == "EXTRACTED"


def test_failed_reconversion_removes_stale_markdown_and_index_link(tmp_path, monkeypatch):
    for name in ["originals", "markdown"]:
        (tmp_path / name).mkdir()
    original = tmp_path / "originals/abc.png"
    original.write_bytes(b"not-an-image-but-converter-is-mocked")
    asset = dict(id="abc", url="https://hnue.edu.vn/abc.png", embedded=False, label="Ảnh", article_ids=["1"], extension=".png", status="DOWNLOADED", path="originals/abc.png", checksum=ingestion.digest(original.read_bytes()))
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Biểu mẫu", "UpdateDate": "2026-01-01"}], "coverage": []}
    monkeypatch.setattr(ingestion, "CONVERTER_VERSION", "stale-link-first")
    monkeypatch.setattr(ingestion, "convert_file", lambda _path: ("Bản Markdown cũ", ""))
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [asset])
    assert (tmp_path / "markdown/abc.md").exists()

    monkeypatch.setattr(ingestion, "CONVERTER_VERSION", "stale-link-second")
    monkeypatch.setattr(ingestion, "convert_file", lambda _path: (_ for _ in ()).throw(ValueError("lỗi chuyển đổi")))
    ingestion.build_store(tmp_path, snapshot, {"1": "Nội dung bài"}, [asset])
    ingestion.report(tmp_path, snapshot, [asset])

    db = sqlite3.connect(tmp_path / "knowledge.sqlite3")
    markdown, markdown_path, status = db.execute("SELECT markdown, markdown_path, conversion_status FROM documents WHERE id='abc'").fetchone()
    assert (markdown, markdown_path, status) == ("", "", "CONVERSION_FAILED")
    assert not (tmp_path / "markdown/abc.md").exists()
    assert "[Markdown](markdown/abc.md)" not in (tmp_path / "INDEX.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["checksum", "bytes", "markdown", "transcription", "download_failed"])
def test_report_never_reuses_stale_evidence(tmp_path, monkeypatch, change):
    for name in ["originals", "markdown", "transcriptions"]:
        (tmp_path / name).mkdir()
    original = tmp_path / "originals/abc.png"
    original.write_bytes(b"original")
    asset = dict(id="abc", url="https://hnue.edu.vn/a.png", embedded=False,
                 label="Ảnh", article_ids=["1"], status="DOWNLOADED", extension=".png",
                 path="originals/abc.png", checksum=ingestion.digest(b"original"))
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1018, "TieuDe": "Bài"}], "coverage": []}
    monkeypatch.setattr(ingestion, "convert_file", lambda _: ("Chữ cũ", ""))
    ingestion.build_store(tmp_path, snapshot, {"1": "Bài"}, [asset])
    if change == "checksum":
        original.write_bytes(b"new")
        asset["checksum"] = ingestion.digest(b"new")
    elif change == "bytes":
        original.write_bytes(b"tampered")
    elif change == "markdown":
        (tmp_path / "markdown/abc.md").write_text("không khớp DB")
    elif change == "transcription":
        (tmp_path / "transcriptions" / (asset["checksum"] + ".md")).write_text("Bản sửa mới")
    else:
        asset.update(status="DOWNLOAD_FAILED", error="Tệp lỗi")
    ingestion.report(tmp_path, snapshot, [asset])
    assert asset["conversion_status"] == ("DOWNLOAD_FAILED" if change == "download_failed" else "PENDING")
    assert "[Markdown](markdown/abc.md)" not in (tmp_path / "INDEX.md").read_text()


def test_drive_variants_merge_and_keep_every_source(tmp_path):
    direct = "https://drive.google.com/file/d/file123/view?usp=sharing"
    doc = "https://docs.google.com/document/d/file123/edit?usp=sharing"
    folder = "https://drive.google.com/drive/folders/folder123"
    rows = [
        {"MaTin": 1, "MaNhomTin": 1013, "NoiDung": f'<a href="{direct}">PDF</a>'},
        {"MaTin": 2, "MaNhomTin": 1014, "NoiDung": f'<a href="{doc}">DOC</a>'},
        {"MaTin": 3, "MaNhomTin": 1018, "NoiDung": f'<a href="{folder}">Folder</a>'},
    ]
    assets, _ = ingestion.enumerate_assets(rows)
    (tmp_path / "sources").mkdir()
    folder_id = ingestion.digest(folder.encode())[:20]
    ingestion.write_json(tmp_path / "sources" / f"folder-{folder_id}.json", [{"id": "file123", "path": "Document.pdf"}])
    ingestion.expand_folders(assets, tmp_path, True)
    url = "https://drive.google.com/file/d/file123/view"
    child = assets[ingestion.digest(url.encode())[:20]]
    assert len(assets) == 2
    assert child["article_ids"] == ["1", "2", "3"]
    assert set(child["source_urls"]) == {direct, doc, url}
    assert child["legacy_ids"] == sorted([ingestion.digest(direct.encode())[:20], ingestion.digest(doc.encode())[:20]])
    assert child["folder_parent_ids"] == [folder_id]


def test_canonicalization_reuses_cached_alias_without_ocr(tmp_path, monkeypatch):
    from docx import Document
    for name in ["originals", "markdown", "manual"]:
        (tmp_path / name).mkdir()
    old_url = "https://drive.google.com/file/d/file123/view?usp=sharing"
    old_id = ingestion.digest(old_url.encode())[:20]
    path = tmp_path / "originals" / (old_id + ".docx")
    doc = Document()
    doc.add_paragraph("Bản gốc")
    doc.save(path)
    old = dict(id=old_id, url=old_url, embedded=False, label="Doc", article_ids=["1"],
               status="DOWNLOADED", path=str(path.relative_to(tmp_path)), extension=".docx", checksum=ingestion.digest(path.read_bytes()))
    snapshot = {"articles": [{"MaTin": 1, "MaNhomTin": 1013, "TieuDe": "Bài", "NoiDung": f'<a href="{old_url}">Doc</a>'}]}
    ingestion.build_store(tmp_path, snapshot, {"1": "Bài"}, [old])
    assets, bodies = ingestion.enumerate_assets(snapshot["articles"])
    canonical = ingestion.download_asset(next(iter(assets.values())), tmp_path, True)
    assert canonical["status"] == "DOWNLOADED"
    assert canonical["path"] == old["path"]
    monkeypatch.setattr(ingestion, "convert_file", lambda _: pytest.fail("Không OCR lại dữ liệu cache hợp lệ"))
    ingestion.build_store(tmp_path, snapshot, bodies, [canonical])
    db = sqlite3.connect(tmp_path / "knowledge.sqlite3")
    assert db.execute("SELECT count(*) FROM documents WHERE kind='ATTACHMENT'").fetchone()[0] == 1
    assert db.execute("SELECT canonical_id FROM document_aliases WHERE alias_id=?", (old_id,)).fetchone()[0] == canonical["id"]
    assert db.execute("SELECT article_ids FROM documents WHERE id=?", (canonical["id"],)).fetchone()[0] == '["1"]'
    assert path.exists()  # Old binary retained, alias record recoverable.


def test_ambiguous_manual_file_is_rejected_and_not_hidden_by_old_http_error(tmp_path):
    for name in ["manual", "originals"]:
        (tmp_path / name).mkdir()
    (tmp_path / "manual/abc.pdf").write_bytes(b"%PDF-old")
    (tmp_path / "manual/abc.docx").write_bytes(b"PK-other")
    asset = dict(id="abc", url="https://hnue.edu.vn/a.pdf", embedded=False, extension=".pdf")
    result = ingestion.download_asset(asset, tmp_path, True)
    ingestion.write_json(tmp_path / "failure-recheck.json", [{**asset, "error": "HTTPStatusError: 404"}])
    ingestion.restore_offline_failure_evidence(tmp_path, [result])
    assert result["status"] == "DOWNLOAD_FAILED"
    assert "nhiều file manual" in result["error"]
    assert not list((tmp_path / "originals").iterdir())


def test_oversized_embedded_image_is_rejected_before_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "LIMIT", 3)
    monkeypatch.setattr(ingestion.base64, "b64decode", lambda *a, **k: pytest.fail("Không được giải mã payload quá lớn"))
    result = ingestion.download_asset(dict(id="abc", embedded=True, data_uri="data:image/png;base64," + "AAAA" * 3), tmp_path, True)
    assert result["status"] == "DOWNLOAD_FAILED"
    assert "trước khi giải mã" in result["error"]


def test_bad_embedded_base64_is_rejected(tmp_path):
    result = ingestion.download_asset(dict(id="abc", embedded=True, data_uri="data:image/png;base64,@@@"), tmp_path, True)
    assert result["status"] == "DOWNLOAD_FAILED"


def test_pdf_image_inspection_failure_keeps_native_text_and_remaining_pages(tmp_path, monkeypatch):
    import pypdf
    from types import SimpleNamespace
    class Page:
        def extract_text(self, **_):
            return "Nội dung trang gốc vẫn có thể đọc được. " * 3

        @property
        def images(self):
            raise ValueError("Image decoder unsupported")

    path = tmp_path / "source.pdf"
    path.write_bytes(b"fake pdf")
    monkeypatch.setattr(pypdf, "PdfReader", lambda _: SimpleNamespace(pages=[Page(), Page()]))
    monkeypatch.setattr(ingestion.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(ValueError("render failed")))
    markdown, warning = ingestion.convert_file(path)
    assert "## Trang 1" in markdown and "## Trang 2" in markdown
    assert "Nội dung trang gốc" in markdown
    assert markdown.count("[NEEDS_OCR:") == 2
    assert "không kiểm tra được ảnh nhúng" in warning


def test_atomic_manifest_preserves_previous_file_on_replace_error(tmp_path, monkeypatch):
    path = tmp_path / "assets.json"
    path.write_text('{"old": true}')
    monkeypatch.setattr(Path, "replace", lambda *a: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(OSError):
        ingestion.write_json(path, {"new": True})
    assert path.read_text() == '{"old": true}'
    assert list(tmp_path.iterdir()) == [path]
