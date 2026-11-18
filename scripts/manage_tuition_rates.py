"""Register immutable, audited VND-per-credit tuition rates in the local RAG archive."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.services.knowledge_store import KnowledgeStore
from app.services.tuition import (
    TuitionRateRegistration,
    create_tuition_rate_schema,
    register_tuition_rate,
    revoke_tuition_rate,
)


def _decimal(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("unit-price phải là Decimal hợp lệ") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise argparse.ArgumentTypeError("unit-price phải là Decimal dương hữu hạn")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/hnue_knowledge"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Tạo schema registry học phí local")
    register = sub.add_parser("register", help="Đăng ký đơn giá VND/tín chỉ với source đã VERIFIED")
    register.add_argument("--program", required=True)
    register.add_argument("--cohort", required=True)
    register.add_argument("--effective-from", required=True)
    register.add_argument("--effective-to")
    register.add_argument("--unit-price", required=True, type=_decimal)
    register.add_argument("--source-document-version-id", required=True, type=int)
    register.add_argument("--source-chunk-id", required=True)
    register.add_argument("--actor", required=True, help="Người reviewer thực hiện audit")
    register.add_argument("--note", required=True, help="Ghi chú audit bắt buộc")
    revoke = sub.add_parser("revoke", help="Thu hồi một rate sai bằng audit append-only")
    revoke.add_argument("--rate-id", required=True)
    revoke.add_argument("--actor", required=True, help="Người reviewer thực hiện audit")
    revoke.add_argument("--note", required=True, help="Lý do thu hồi bắt buộc")
    args = parser.parse_args()
    store = KnowledgeStore(args.root / "rag.sqlite3")
    if args.command == "init":
        create_tuition_rate_schema(store)
        print({"status": "INITIALIZED", "path": str(store.path)})
        return
    if args.command == "revoke":
        revoke_tuition_rate(store, args.rate_id, actor=args.actor, note=args.note)
        print({"status": "REVOKED", "rate_id": args.rate_id})
        return
    rate_id = register_tuition_rate(
        store,
        TuitionRateRegistration(
            program=args.program, cohort=args.cohort, effective_from=args.effective_from,
            effective_to=args.effective_to, unit_price=args.unit_price,
            source_document_version_id=args.source_document_version_id,
            source_chunk_id=args.source_chunk_id, actor=args.actor, note=args.note,
        ),
    )
    print({"status": "REGISTERED", "rate_id": rate_id, "currency": "VND"})


if __name__ == "__main__":
    main()
