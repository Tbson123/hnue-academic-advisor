"""Prepare local credential files and least-privilege PostgreSQL service roles."""
import argparse
import json
import os
from pathlib import Path
import secrets

import psycopg
from psycopg import sql
from sqlalchemy.engine import make_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--app-report', type=Path)
    parser.add_argument('--rag-report', type=Path)
    parser.add_argument('--url', default='postgresql://postgres@127.0.0.1:15432/hnue')
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[1]/'data/postgres')
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    for name in ['admin-password', 'app-password', 'rag-password']:
        path = root/name
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w') as stream:
                stream.write(secrets.token_urlsafe(36)+'\n')
    if args.prepare_only:
        print('Credential files prepared; existing credentials kept, values not displayed')
        return
    url = make_url(args.url).set(drivername='postgresql', password=(root/'admin-password').read_text().strip())
    try:
        with psycopg.connect(url.render_as_string(hide_password=False)) as connection:
            for role, filename in [('hnue_app', 'app-password'), ('hnue_rag', 'rag-password')]:
                if not connection.execute('SELECT 1 FROM pg_roles WHERE rolname=%s', (role,)).fetchone():
                    connection.execute(sql.SQL('CREATE ROLE {} LOGIN PASSWORD {}').format(
                        sql.Identifier(role), sql.Literal((root/filename).read_text().strip())))
                connection.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(sql.Identifier(url.database), sql.Identifier(role)))
                connection.execute(sql.SQL('GRANT USAGE ON SCHEMA public TO {}').format(sql.Identifier(role)))
            connection.execute('GRANT CREATE ON SCHEMA public TO hnue_app')
            connection.execute('ALTER ROLE hnue_rag SET default_transaction_read_only=on')
            for kind, role, path in [('app', 'hnue_app', args.app_report), ('rag', 'hnue_rag', args.rag_report)]:
                if path is None:
                    continue
                report = json.loads(path.read_text())
                assert report['verified'] and report['kind'] == kind
                for table in report['tables']:
                    assert table.startswith(('knowledge_', 'tuition_')) if kind == 'rag' else not table.startswith(('knowledge_', 'tuition_'))
                    privileges = 'SELECT' if kind == 'rag' else 'SELECT,INSERT,UPDATE,DELETE'
                    connection.execute(sql.SQL('GRANT '+privileges+' ON TABLE {} TO {}').format(sql.Identifier(table), sql.Identifier(role)))
            # Imported account tables belong to the importer; app migrations need this FK reference.
            if connection.execute("SELECT to_regclass('app_users')").fetchone()[0]:
                connection.execute('GRANT REFERENCES (id) ON TABLE app_users TO hnue_app')
            if connection.execute("SELECT to_regclass('knowledge_lexical_terms')").fetchone()[0]:
                connection.execute('GRANT SELECT ON knowledge_lexical_terms TO hnue_rag')
            for (name,) in connection.execute("SELECT sequencename FROM pg_sequences WHERE schemaname='public' AND sequencename NOT LIKE 'knowledge_%'"):
                connection.execute(sql.SQL('GRANT USAGE,SELECT ON SEQUENCE {} TO hnue_app').format(sql.Identifier(name)))
        print('Application and read-only knowledge roles initialized')
    except psycopg.Error as exc:
        print('PostgreSQL initialization stopped:', type(exc).__name__, exc.sqlstate)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
