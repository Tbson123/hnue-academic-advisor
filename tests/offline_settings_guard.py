"""Isolation shared by the optional flow2 pytest plugin and its Python subprocesses."""
import builtins
import io
from pathlib import Path
import socket

from pydantic_settings.sources import DotEnvSettingsSource

# Patch before importing any app module; pydantic normally loads .env in __init__.
DotEnvSettingsSource._read_env_files = lambda self: {}


def check_path(path):
    if isinstance(path, (str, bytes, Path)):
        name = str(path)
        filename = Path(name).name
        if (filename == '.env' or filename.startswith('.env.') or '/data/postgres/' in name
                or '/.codex/' in name or '/.config/gcloud/' in name
                or filename in {'application_default_credentials.json', 'credentials.json', 'service-account.json'}):
            raise AssertionError('Offline tests attempted a forbidden file read')


_original_builtin_open = builtins.open
_original_io_open = io.open


def guarded_builtin_open(file, *args, **kwargs):
    check_path(file)
    return _original_builtin_open(file, *args, **kwargs)


def guarded_io_open(file, *args, **kwargs):
    check_path(file)
    return _original_io_open(file, *args, **kwargs)


builtins.open = guarded_builtin_open
io.open = guarded_io_open


def forbidden_connect(*args, **kwargs):
    raise AssertionError('Offline flow2 tests attempted a real network connection')


# MockTransport, ASGITransport and local event-loop socket pairs still work.
socket.socket.connect = forbidden_connect
socket.socket.connect_ex = forbidden_connect
