"""Local, explicit metadata review commands for the HNUE knowledge archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.services.knowledge_store import KnowledgeStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/hnue_knowledge"))
    sub = parser.add_subparsers(dest="command", required=True)
    bridge = sub.add_parser("bridge", help="Nhập kho documents legacy, giữ NEEDS_REVIEW")
    bridge.add_argument("--source", type=Path, required=True)
    bridge.add_argument("--actor", required=True)
    review = sub.add_parser("review", help="Thêm bản ghi audit metadata cho một version")
    review.add_argument("--version-id", type=int, required=True)
    review.add_argument("--status", choices=["NEEDS_REVIEW", "VERIFIED", "REVOKED"], required=True)
    review.add_argument("--document-type")
    review.add_argument("--scope", choices=["UNKNOWN", "GLOBAL", "PROGRAM", "PROGRAM_COHORT"], default="UNKNOWN")
    review.add_argument("--program")
    review.add_argument("--cohort")
    review.add_argument("--effective-from")
    review.add_argument("--effective-to")
    review.add_argument("--form-url")
    review.add_argument("--revoked-at")
    review.add_argument("--superseded-by-version-id", type=int)
    review.add_argument("--note", required=True)
    review.add_argument("--actor", required=True)
    review.add_argument("--details-json", type=Path, help="JSON chứa issuing_authority/document_year/document_number/issued_on và evidence")
    sub.add_parser("extract", help="Bổ sung schema và trích metadata ứng viên; không xác minh hiệu lực")
    inspect = sub.add_parser("inspect", help="Xem metadata/căn cứ và điều/mục của một chunk")
    inspect.add_argument("--version-id", type=int, required=True)
    inspect.add_argument("--chunk-id", required=True)
    conflict = sub.add_parser("register-conflict", help="Đăng ký hai version đã được operator xác nhận mâu thuẫn")
    conflict.add_argument("--version-id", type=int, required=True)
    conflict.add_argument("--conflicting-version-id", type=int, required=True)
    conflict.add_argument("--note", required=True)
    conflict.add_argument("--actor", required=True)
    resolve = sub.add_parser("resolve-conflict", help="Thêm audit rằng conflict đã được giải quyết")
    resolve.add_argument("--conflict-id", type=int, required=True)
    resolve.add_argument("--note", required=True)
    resolve.add_argument("--actor", required=True)
    args = parser.parse_args()
    store = KnowledgeStore(args.root / "rag.sqlite3")
    if args.command == "extract":
        print({"extracted_versions": store.extract_metadata()})
        return
    if args.command == "inspect":
        from app.services.knowledge_metadata import metadata_for_chunk
        with store.read_connection() as db:
            print(json.dumps(metadata_for_chunk(db, args.version_id, args.chunk_id), ensure_ascii=False, indent=2))
        return
    if args.command == "bridge":
        print(store.import_legacy_archive(args.source, actor=args.actor))
        return
    if args.command == "register-conflict":
        result = store.register_conflict(
            args.version_id, args.conflicting_version_id, note=args.note, actor=args.actor,
        )
        print({**result, "version_id": args.version_id,
               "conflicting_version_id": args.conflicting_version_id})
        return
    if args.command == "resolve-conflict":
        revision_id = store.resolve_conflict(args.conflict_id, note=args.note, actor=args.actor)
        print({"conflict_revision_id": revision_id, "conflict_id": args.conflict_id})
        return
    metadata_id = store.review_metadata(
        args.version_id, verification_status=args.status, document_type=args.document_type,
        scope=args.scope, program=args.program, cohort=args.cohort, effective_from=args.effective_from,
        effective_to=args.effective_to, form_url=args.form_url, revoked_at=args.revoked_at,
        superseded_by_version_id=args.superseded_by_version_id, note=args.note, actor=args.actor,
        details=json.loads(args.details_json.read_text(encoding='utf-8')) if args.details_json else None,
    )
    print({"metadata_revision_id": metadata_id, "version_id": args.version_id})


if __name__ == "__main__":
    main()
