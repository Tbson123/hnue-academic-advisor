"""Offline model identity check. No SSH, model loading, token or settings access.

On EACH machine, before enabling its router:
  python3 scripts/compare_router_model_hashes.py manifest --base /path/base.gguf \
      --adapter /path/epoch2.gguf --out /tmp/router-machine.json
Copy only the server manifest to the user's machine, then:
  python3 scripts/compare_router_model_hashes.py compare /tmp/router-local.json /tmp/router-gpu38.json

Exit 0: both base and adapter match; 1: mismatch; 2: invalid input.
Fresh manifests prove file identity only, not which files a running server loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


ROLES = ("base", "adapter")


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if not size:
        raise ValueError("Empty model file")
    return {"sha256": digest.hexdigest(), "bytes": size}


def read_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"version", "files"} or data["version"] != 1:
        raise ValueError("Invalid manifest")
    files = data["files"]
    if not isinstance(files, dict) or set(files) != set(ROLES):
        raise ValueError("Both base and adapter are required")
    for item in files.values():
        if (not isinstance(item, dict) or set(item) != {"sha256", "bytes"}
                or not isinstance(item["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                or type(item["bytes"]) is not int or item["bytes"] <= 0):
            raise ValueError("Invalid file identity")
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--base", required=True, type=Path)
    manifest.add_argument("--adapter", required=True, type=Path)
    manifest.add_argument("--out", required=True, type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("local", type=Path)
    compare.add_argument("server", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "manifest":
            if args.base.resolve() == args.adapter.resolve():
                raise ValueError("Base and adapter must be separate files")
            data = {"version": 1, "files": {role: file_identity(getattr(args, role)) for role in ROLES}}
            # Do not overwrite model files or an earlier manifest.
            with args.out.open("x", encoding="utf-8") as output:
                output.write(json.dumps(data, indent=2) + "\n")
            print("Model manifest created (base + adapter).")
            return 0
        local, server = read_manifest(args.local), read_manifest(args.server)
        mismatch = [role for role in ROLES if local[role] != server[role]]
        for role in ROLES:
            print(f"{role}: {'MISMATCH' if role in mismatch else 'MATCH'}")
        return int(bool(mismatch))
    except (OSError, ValueError, TypeError):
        print("Model identity check failed: unreadable file or invalid input.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
