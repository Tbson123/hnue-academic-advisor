#!/usr/bin/env bash
# Rebuild and restart the advisor + notice-worker containers with the full override set from the runbook.
# Run from the repository root. Only run after the person has approved a deploy.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/init_app_secrets.sh

# Migrations run on start, so take a database backup first; a failed backup stops the deploy.
bash scripts/backup_database.sh

# The image tag is reused by every build: keep the running image (newest 3) so a bad deploy can be rolled back.
running="$(docker inspect -f '{{.Image}}' $(docker compose -f compose.yaml ps -q advisor) 2>/dev/null || true)"
if [ -n "$running" ]; then
  # A rollback copy is a convenience: its absence must not stop the deploy.
  docker tag "$running" "hnue-advisor-rollback:$(date +%Y%m%d-%H%M%S)" 2>/dev/null \
    || echo "Không lưu được image đang chạy để quay lại; vẫn tiếp tục deploy." >&2
  docker images hnue-advisor-rollback --format '{{.Repository}}:{{.Tag}}' | sort -r | tail -n +4 | xargs -r docker rmi >/dev/null
fi

exec docker compose -f compose.yaml -f compose.vertex.yaml -f compose.rag.yaml -f compose.inference.yaml -f compose.context.yaml \
  up -d --build --no-deps advisor notice-worker
