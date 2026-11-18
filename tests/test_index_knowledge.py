import json
from pathlib import Path
import sqlite3
import subprocess
import sys


def _legacy_archive(root: Path) -> None:
    db = sqlite3.connect(root / "knowledge.sqlite3")
    db.execute("""CREATE TABLE documents (
        id TEXT PRIMARY KEY, kind TEXT, title TEXT, category TEXT, source_url TEXT,
        article_ids TEXT, published_at TEXT, effective_from TEXT, verification_status TEXT,
        conversion_status TEXT, markdown TEXT, markdown_path TEXT, original_path TEXT,
        checksum TEXT, warnings TEXT, imported_at TEXT
    )""")
    for identifier, status in (("extracted", "EXTRACTED"), ("ocr", "NEEDS_OCR")):
        db.execute("INSERT INTO documents VALUES (?, 'ATTACHMENT', ?, '', ?, '[]', NULL, NULL, 'NEEDS_REVIEW', ?, ?, NULL, NULL, ?, '', '')", (
            identifier, identifier, f"https://hnue.edu.vn/{identifier}.pdf", status,
            "# Trang 1\n\nNội dung " + "đủ dài " * 30, identifier,
        ))
    db.commit(); db.close()


def test_index_cli_builds_only_extracted_immutable_chunks_without_model(tmp_path):
    _legacy_archive(tmp_path)
    command = [sys.executable, "scripts/index_knowledge.py", "--root", str(tmp_path), "--child-chars", "200", "--overlap", "20"]
    first = subprocess.run(command, cwd=Path(__file__).parents[1], check=True, text=True, capture_output=True)
    second = subprocess.run(command, cwd=Path(__file__).parents[1], check=True, text=True, capture_output=True)

    first_result, second_result = json.loads(first.stdout), json.loads(second.stdout)
    assert first_result["imported_versions"] == 2
    assert first_result["extracted_versions"] == 1 and first_result["child_chunks"] > 0
    assert first_result["vector_chunks"] is None
    assert second_result["imported_versions"] == 0
    assert second_result["child_chunks"] == first_result["child_chunks"]


def test_index_cli_candidate_preserves_live_archive_and_citation_rows(tmp_path):
    _legacy_archive(tmp_path)
    base = [sys.executable, 'scripts/index_knowledge.py', '--root', str(tmp_path)]
    subprocess.run([*base, '--strategy', 'legacy'], check=True, text=True, capture_output=True)
    live = tmp_path / 'rag.sqlite3'
    original = live.read_bytes()
    candidate = tmp_path / 'rag-candidate.sqlite3'
    result = subprocess.run([*base, '--output', str(candidate)], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout)['chunk_strategy'] == 'semantic'
    assert live.read_bytes() == original
    with sqlite3.connect(live) as db:
        old = db.execute('SELECT * FROM knowledge_chunks ORDER BY id').fetchall()
    with sqlite3.connect(candidate) as db:
        assert db.execute('SELECT COUNT(*) FROM knowledge_semantic_generations WHERE active=1').fetchone()[0] == 1
        assert all(db.execute('SELECT * FROM knowledge_chunks WHERE id=?', (r[0],)).fetchone() == r for r in old)
    rerun = subprocess.run([*base, '--output', str(candidate)], text=True, capture_output=True)
    assert rerun.returncode != 0 and 'output' in rerun.stderr
