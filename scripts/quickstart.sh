#!/usr/bin/env bash
# Start the app on this machine with generated local credentials and an empty database.
# Safe to run again: existing credentials and data are kept.
set -euo pipefail
cd "$(dirname "$0")/.."

umask 077
mkdir -p data/postgres
chmod 700 data/postgres
for name in admin-password app-password rag-password; do
  [ -s "data/postgres/$name" ] || openssl rand -hex 32 >"data/postgres/$name"
done
if [ ! -f .env ]; then
  printf 'APP_ADMIN_USERNAME=admin\nAPP_ADMIN_PASSWORD=%s\n' "$(openssl rand -hex 12)" >.env
fi
bash scripts/init_app_secrets.sh
# The containers run as uid 1000 and read these files through bind mounts.
if [ "$(id -u)" != "1000" ]; then
  chmod 755 data data/postgres data/secrets
  chmod 644 data/postgres/app-password data/postgres/rag-password data/secrets/*
fi

docker compose up -d --wait postgres
app_password="$(cat data/postgres/app-password)"
rag_password="$(cat data/postgres/rag-password)"
docker compose exec -T postgres psql -q -U postgres -d hnue -v ON_ERROR_STOP=1 \
  -v app_password="$app_password" -v rag_password="$rag_password" <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
SELECT 'CREATE ROLE hnue_app LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'hnue_app') \gexec
SELECT 'CREATE ROLE hnue_rag LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'hnue_rag') \gexec
ALTER ROLE hnue_app PASSWORD :'app_password';
ALTER ROLE hnue_rag PASSWORD :'rag_password';
ALTER ROLE hnue_rag SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE hnue TO hnue_app, hnue_rag;
GRANT USAGE ON SCHEMA public TO hnue_app, hnue_rag;
GRANT CREATE ON SCHEMA public TO hnue_app;
SQL

docker compose up -d --build --wait advisor notice-worker
echo
echo "App: http://localhost:${APP_PORT:-8000}"
echo "Admin login: username and password are in the local .env file (APP_ADMIN_USERNAME, APP_ADMIN_PASSWORD)."
