"""PostgreSQL connections for the existing source-bound knowledge contract."""
from contextlib import contextmanager

import psycopg

from app.services.knowledge_store import KnowledgeStore, KnowledgeStoreUnavailable


class KnowledgeRow(dict):
    def __getitem__(self, key):
        return tuple(self.values())[key] if isinstance(key, int) else super().__getitem__(key)


def _row_factory(cursor):
    names = [column.name for column in cursor.description] if cursor.description else []
    return lambda values: KnowledgeRow(zip(names, values))


class KnowledgeConnection:
    dialect = "postgresql"

    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, parameters=()):
        # Shared archive readers use qmark parameters, never interpolated user values.
        return self.connection.execute(sql.replace("?", "%s"), parameters)

    def has_table(self, name):
        return self.execute("SELECT to_regclass(?)", (name,)).fetchone()[0] is not None


class PostgresKnowledgeStore(KnowledgeStore):
    dialect = "postgresql"

    def __init__(self, url):
        self._url = url

    @contextmanager
    def connection(self):
        try:
            with psycopg.connect(self._url, row_factory=_row_factory, connect_timeout=5) as connection:
                yield KnowledgeConnection(connection)
        except psycopg.Error as exc:
            raise KnowledgeStoreUnavailable("Không thể truy cập kho PostgreSQL") from exc

    @contextmanager
    def read_connection(self):
        with self.connection() as connection:
            connection.execute("SET TRANSACTION READ ONLY")
            yield connection
