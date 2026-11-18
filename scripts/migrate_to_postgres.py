"""Copy a read-only SQLite snapshot into empty PostgreSQL tables, verifying every row."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

from sqlalchemy import MetaData, create_engine, func, inspect, select, text
from sqlalchemy.engine import make_url


def _json_value(value):
    if isinstance(value, Decimal):
        return {"decimal": str(value.normalize())}
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(type(value).__name__)


def _digest(connection, table):
    columns = list(table.columns)
    statement = select(*columns).order_by(*table.primary_key.columns)
    digest, count = hashlib.sha256(), 0
    with connection.execute(statement.execution_options(stream_results=True)) as result:
        for row in result:
            digest.update(json.dumps(list(row), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), default=_json_value).encode())
            digest.update(b"\n")
            count += 1
    return count, digest.hexdigest()


def migrate_archive(source_path: Path, target_url, *, kind: str, schema: str = "public"):
    if not source_path.is_file():
        raise ValueError("Source snapshot does not exist")
    if kind not in {"app", "rag"} or not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
        raise ValueError("Invalid migration kind/schema")
    source = create_engine(f"sqlite:///file:{source_path.resolve()}?mode=ro&uri=true")
    target = create_engine(target_url, hide_parameters=True)
    report = {"kind": kind, "tables": {}, "verified": False}
    try:
        with source.connect() as source_connection, target.begin() as destination:
            names = [name for name in inspect(source_connection).get_table_names()
                if not name.startswith("sqlite_") and not name.startswith("knowledge_chunks_fts")]
            if kind == "rag":
                names = [name for name in names if name.startswith("knowledge_") or name.startswith("tuition_")]
            metadata = MetaData()
            metadata.reflect(bind=source_connection, only=names)
            if any(not table.primary_key.columns for table in metadata.tables.values()):
                raise ValueError("A source table has no stable primary key")
            if schema != "public":
                destination.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            copied = MetaData(schema=schema)
            for table in metadata.sorted_tables:
                clone = table.to_metadata(copied, schema=schema)
                for column in clone.columns:
                    column.type = column.type.as_generic()
                for foreign_key in clone.foreign_key_constraints:
                    foreign_key.deferrable = True
                    foreign_key.initially = "DEFERRED"
            copied.create_all(destination)
            for table in copied.sorted_tables:
                if destination.scalar(select(func.count()).select_from(table)):
                    raise ValueError(f"Target table is not empty: {table.name}")
            for table in metadata.sorted_tables:
                destination_table = copied.tables[f"{schema}.{table.name}"]
                with source_connection.execute(select(table).execution_options(stream_results=True)) as rows:
                    for batch in rows.mappings().partitions(256):
                        destination.execute(destination_table.insert(), list(batch))
                source_count, source_digest = _digest(source_connection, table)
                target_count, target_digest = _digest(destination, destination_table)
                if (source_count, source_digest) != (target_count, target_digest):
                    raise ValueError(f"Row verification failed: {table.name}")
                report["tables"][table.name] = {"rows": source_count, "verified": True}
                primary_key = list(destination_table.primary_key.columns)
                if len(primary_key) == 1 and primary_key[0].type.python_type is int:
                    sequence = destination.scalar(text("SELECT pg_get_serial_sequence(:table,:column)"),
                        {"table": f"{schema}.{table.name}", "column": primary_key[0].name})
                    if sequence:
                        highest = destination.scalar(select(func.max(primary_key[0])))
                        destination.execute(text("SELECT setval(CAST(:sequence AS regclass),:highest,:populated)"),
                            {"sequence": sequence, "highest": highest or 1, "populated": highest is not None})
            destination.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
            if kind == "rag":
                _rag_indexes(source_connection, destination, schema, report)
            # Deferred foreign keys are checked before marking the import successful.
            destination.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
            report["verified"] = True
    finally:
        source.dispose()
        target.dispose()
    return report


def _rag_indexes(source, destination, schema, report):
    prefix = f'"{schema}".'
    destination.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    destination.execute(text("CREATE EXTENSION IF NOT EXISTS unaccent"))
    destination.execute(text(f"ALTER TABLE {prefix}knowledge_chunk_vectors ADD COLUMN embedding vector "
        "GENERATED ALWAYS AS (vector_json::vector) STORED"))
    destination.execute(text(f"ALTER TABLE {prefix}knowledge_chunk_vectors ADD CONSTRAINT valid_embedding "
        "CHECK (vector_dims(embedding)=dimensions AND vector_norm(embedding)>0)"))
    destination.execute(text(f"CREATE TEXT SEARCH CONFIGURATION {prefix}hnue_simple (COPY=pg_catalog.simple)"))
    destination.execute(text(f"ALTER TEXT SEARCH CONFIGURATION {prefix}hnue_simple "
        "ALTER MAPPING FOR hword,hword_part,word WITH public.unaccent,pg_catalog.simple"))
    destination.execute(text(f"CREATE TABLE {prefix}knowledge_chunks_fts "
        "(chunk_id TEXT PRIMARY KEY REFERENCES " + prefix + "knowledge_chunks(id),text TEXT NOT NULL,search_terms TSVECTOR NOT NULL)"))
    rows = source.exec_driver_sql("SELECT chunk_id,text FROM knowledge_chunks_fts ORDER BY chunk_id")
    count = 0
    for batch in rows.partitions(256):
        destination.execute(text(f"INSERT INTO {prefix}knowledge_chunks_fts (chunk_id,text,search_terms) "
            f"VALUES (:chunk,:text,to_tsvector('{schema}.hnue_simple',:text))"),
            [{"chunk": row[0], "text": row[1]} for row in batch])
        count += len(batch)
    destination.execute(text(f"CREATE INDEX knowledge_chunks_search ON {prefix}knowledge_chunks_fts USING GIN(search_terms)"))
    destination.execute(text(f"ALTER TABLE {prefix}knowledge_chunks_fts ADD COLUMN document_length INTEGER"))
    destination.execute(text(f"UPDATE {prefix}knowledge_chunks_fts f SET document_length="
        "(SELECT coalesce(sum(cardinality(positions)),0) FROM unnest(f.search_terms))"))
    destination.execute(text(f"ALTER TABLE {prefix}knowledge_chunks_fts ALTER COLUMN document_length SET NOT NULL"))
    destination.execute(text(f"CREATE TABLE {prefix}knowledge_lexical_terms AS SELECT word,ndoc AS documents "
        f"FROM ts_stat('SELECT search_terms FROM {schema}.knowledge_chunks_fts')"))
    destination.execute(text(f"ALTER TABLE {prefix}knowledge_lexical_terms ADD PRIMARY KEY(word)"))

    for name, table, columns in [
        ("knowledge_latest_metadata", "knowledge_metadata_revisions", "version_id,id DESC"),
        ("knowledge_latest_version", "knowledge_document_versions", "document_id,id DESC"),
        ("knowledge_vector_model", "knowledge_chunk_vectors", "model_id,dimensions"),
        ("knowledge_active_generation", "knowledge_semantic_generations", "version_id,active"),
    ]:
        destination.execute(text(f"CREATE INDEX IF NOT EXISTS {name} ON {prefix}{table} ({columns})"))
    source_rows = source.exec_driver_sql("SELECT chunk_id,text FROM knowledge_chunks_fts ORDER BY chunk_id")
    target_rows = destination.execute(text(f"SELECT chunk_id,text FROM {prefix}knowledge_chunks_fts ORDER BY chunk_id"))
    digest_source, digest_target = hashlib.sha256(), hashlib.sha256()
    for result, digest in [(source_rows, digest_source), (target_rows, digest_target)]:
        for row in result:
            digest.update(json.dumps(list(row), ensure_ascii=False).encode())
            digest.update(b"\n")
    if digest_source.digest() != digest_target.digest():
        raise ValueError("Lexical index text verification failed")
    report["tables"]["knowledge_chunks_fts"] = {"rows": count, "verified": True}
    report["vectors"] = destination.scalar(text(f"SELECT count(*) FROM {prefix}knowledge_chunk_vectors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target-url", required=True, help="URL without credentials; read password from file")
    parser.add_argument("--password-file", type=Path, required=True)
    parser.add_argument("--kind", choices=["app", "rag"], required=True)
    parser.add_argument("--schema", default="public")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report file already exists; use a new path")
    url = make_url(args.target_url).set(drivername="postgresql+psycopg",
        password=args.password_file.read_text().strip())
    try:
        report = migrate_archive(args.source, url, kind=args.kind, schema=args.schema)
    except Exception as exc:
        # Database exception details can include private row values or credentials.
        print(f"Migration stopped: {type(exc).__name__}. Existing source and target data were retained.", file=sys.stderr)
        raise SystemExit(1)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
