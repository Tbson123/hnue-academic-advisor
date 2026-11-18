import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.compare_router_model_hashes import main


def manifest(tmp_path, name, base=b'synthetic-base', adapter=b'synthetic-adapter'):
    folder = tmp_path / name
    folder.mkdir()
    for role, data in [('base', base), ('adapter', adapter)]:
        (folder / role).write_bytes(data)
    output = folder / 'manifest.json'
    assert main(['manifest', '--base', str(folder / 'base'), '--adapter', str(folder / 'adapter'),
                 '--out', str(output)]) == 0
    return output


def test_hashes_both_files_and_compares_across_different_paths(tmp_path):
    local, server = manifest(tmp_path, 'local'), manifest(tmp_path, 'server')
    assert main(['compare', str(local), str(server)]) == 0
    identity = json.loads(local.read_text())
    assert identity['files']['base'] == {'bytes': len(b'synthetic-base'),
        'sha256': hashlib.sha256(b'synthetic-base').hexdigest()}
    assert str(tmp_path) not in local.read_text()


@pytest.mark.parametrize('role', ['base', 'adapter'])
def test_changed_model_or_adapter_fails(tmp_path, role):
    local = manifest(tmp_path, 'local')
    server = manifest(tmp_path, 'server', **{role: b'different'})
    assert main(['compare', str(local), str(server)]) == 1


@pytest.mark.parametrize('data', [{}, {'version': 1, 'files': {}},
    {'version': 1, 'files': {'base': {}, 'adapter': {}}}, []])
def test_missing_or_invalid_manifest_is_not_a_match(tmp_path, data):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(data))
    assert main(['compare', str(path), str(path)]) == 2


def test_no_overwrite_and_no_empty_model(tmp_path):
    path = manifest(tmp_path, 'local')
    base, adapter = path.parent / 'base', path.parent / 'adapter'
    assert main(['manifest', '--base', str(base), '--adapter', str(adapter), '--out', str(base)]) == 2
    assert base.read_bytes() == b'synthetic-base'
    base.write_bytes(b'')
    assert main(['manifest', '--base', str(base), '--adapter', str(adapter), '--out', str(tmp_path / 'new')]) == 2


def test_cli_exit_status(tmp_path):
    local, server = manifest(tmp_path, 'local'), manifest(tmp_path, 'server', adapter=b'different')
    script = Path(__file__).resolve().parents[1] / 'scripts/compare_router_model_hashes.py'
    result = subprocess.run([sys.executable, str(script), 'compare', str(local), str(server)],
                            capture_output=True, text=True)
    assert result.returncode == 1 and 'adapter: MISMATCH' in result.stdout
