"""Opt-in only: pytest -p tests.offline_flow2. No .env, credentials or live network.

A temporary sitecustomize carries the same restrictions into Python subprocesses,
including Alembic. Normal application startup and other pytest invocations are unchanged.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tests import offline_settings_guard  # noqa: F401, must precede app imports

os.environ['DATABASE_URL'] = 'sqlite:///:memory:'
os.environ['DIALOGUE_ROUTER_PROVIDER'] = 'gemini'
os.environ['GOOGLE_API_KEY'] = 'synthetic-test-key'
os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'false'
# Never permit a pre-existing integration setting to select a real DB/password file.
for key in ('DATABASE_PASSWORD_FILE', 'KNOWLEDGE_DATABASE_PASSWORD_FILE', 'LOCAL_ROUTER_TOKEN_FILE',
            'HNUE_TEST_POSTGRES_URL', 'HNUE_TEST_POSTGRES_PASSWORD_FILE'):
    os.environ.pop(key, None)

from app.core.config import get_settings
get_settings.cache_clear()

_guard_folder = TemporaryDirectory(prefix='hnue-offline-python-')
Path(_guard_folder.name, 'sitecustomize.py').write_text('import tests.offline_settings_guard\n')
os.environ['PYTHONPATH'] = os.pathsep.join([_guard_folder.name,
    str(Path(__file__).resolve().parents[1]), os.environ.get('PYTHONPATH', '')])


def pytest_unconfigure(config):
    _guard_folder.cleanup()
