import os
from pathlib import Path
import secrets
import subprocess
import sys

import pytest
import yaml

from app.core.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_keep_gemini_and_bound_fallback_without_reading_token(tmp_path):
    settings = Settings(_env_file=None, local_router_token_file=tmp_path / 'not-read')
    assert settings.dialogue_router_provider == 'gemini'
    assert settings.local_router_timeout_seconds == 15
    assert settings.local_router_fallback_timeout_seconds == 30
    for limit in [0, -1, 31]:
        with pytest.raises(ValueError):
            Settings(_env_file=None, local_router_fallback_timeout_seconds=limit)


def test_compose_mount_is_explicit_and_does_not_require_secret_for_gemini():
    base = yaml.safe_load((ROOT / 'compose.yaml').read_text())
    override = yaml.safe_load((ROOT / 'compose.context.yaml').read_text())
    assert base['services']['advisor']['environment']['DIALOGUE_ROUTER_PROVIDER'] == '${DIALOGUE_ROUTER_PROVIDER:-gemini}'
    assert 'local_router_token' not in base['secrets']
    assert override['services']['advisor']['environment']['LOCAL_ROUTER_TOKEN_FILE'] == '/run/secrets/local_router_token'
    token_mount = next(item for item in override['services']['advisor']['volumes']
                       if item['target'] == '/run/secrets/local_router_token')
    assert token_mount['read_only'] is True and token_mount['bind']['create_host_path'] is False


@pytest.mark.parametrize('key_state', ['missing', 'empty', 'absent', 'valid'])
def test_cpu_launcher_requires_key_file_and_never_places_key_value_in_args(tmp_path, key_state):
    runtime = tmp_path / 'runtime'
    (runtime / 'bin').mkdir(parents=True)
    binary = runtime / 'bin/llama-server'
    # Fake executable, never load a model. Capture argv only.
    binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE_ARGS"\n')
    binary.chmod(0o700)
    token = tmp_path / 'synthetic-token'
    secret = secrets.token_hex(16)
    if key_state != 'absent':
        token.write_text('' if key_state == 'empty' else secret)
    capture = tmp_path / 'argv'
    env = {**os.environ, 'LOCAL_ROUTER_HOME': str(runtime), 'CAPTURE_ARGS': str(capture)}
    env.pop('LOCAL_ROUTER_TOKEN_FILE', None)
    if key_state != 'missing':
        env['LOCAL_ROUTER_TOKEN_FILE'] = str(token)
    result = subprocess.run(['bash', str(ROOT / 'deploy/local-router-serve.sh')], env=env,
                            capture_output=True, text=True)
    if key_state != 'valid':
        assert result.returncode != 0 and not capture.exists()
    else:
        assert result.returncode == 0
        arguments = capture.read_text().splitlines()
        assert arguments[arguments.index('--api-key-file') + 1] == str(token)
        assert '--api-key' not in arguments and secret not in capture.read_text()
    assert secret not in result.stdout + result.stderr


def test_offline_guard_reaches_python_subprocess(tmp_path):
    if 'tests.offline_settings_guard' not in sys.modules:
        pytest.skip('Run with -p tests.offline_flow2 to verify subprocess isolation')
    code = '''
from pathlib import Path
from pydantic_settings.sources import DotEnvSettingsSource
from app.core.config import Settings
assert DotEnvSettingsSource._read_env_files.__module__ == 'tests.offline_settings_guard'
assert Settings().google_api_key == 'synthetic-test-key'
try:
    Path('.env').open()
except AssertionError:
    pass
else:
    raise AssertionError('Forbidden read was not blocked')
import socket
assert socket.socket.connect.__module__ == 'tests.offline_settings_guard'
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=dict(os.environ),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
