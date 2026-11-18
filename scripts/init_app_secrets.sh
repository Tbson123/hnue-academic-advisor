#!/usr/bin/env bash
# Create the secret files the containers read. An existing file is never overwritten.
# On first run the value is taken from .env; afterwards it can be removed from .env.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p data/secrets
chmod 700 data/secrets
[ -f .env ] && chmod 600 .env
python3 - <<'PY'
from pathlib import Path

values = {}
if Path(".env").is_file():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and not key.lstrip().startswith("#"):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            values[key.strip()] = value
for variable, name in (("HNUE_PASSWORD", "hnue_password"), ("DTDH_API_KEY", "dtdh_api_key")):
    path = Path("data/secrets") / name
    if not path.exists():
        path.write_text(values.get(variable, ""), encoding="utf-8")
    path.chmod(0o600)
PY
