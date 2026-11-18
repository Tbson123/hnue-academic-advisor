#!/usr/bin/env bash
# Back up the app database to HNUE_BACKUP_DIR (default ~/hnue-backups) and keep the newest HNUE_BACKUP_KEEP (default 14).
# A backup holds accounts and chat history: it is encrypted to the key from setup_backup_encryption.sh, and the
# folder and files are readable by this user only.
set -euo pipefail
cd "$(dirname "$0")/.."

backup_dir="${HNUE_BACKUP_DIR:-$HOME/hnue-backups}"
keep="${HNUE_BACKUP_KEEP:-14}"
key_dir="${HNUE_BACKUP_KEY_DIR:-$HOME/.config/hnue-backup}"
compose=(docker compose -f compose.yaml)
umask 077
mkdir -p "$backup_dir"
chmod 700 "$backup_dir"

exec 9>"$backup_dir/.lock"
flock -n 9 || { echo "Một lần backup khác đang chạy" >&2; exit 1; }

stamp="$(date +%Y%m%d-%H%M%S)"
target="$backup_dir/hnue-$stamp"
trap 'rm -f "$target".dump.tmp "$target".roles.sql.tmp "$target".dump.gpg.tmp "$target".roles.sql.gpg.tmp' EXIT

"${compose[@]}" exec -T postgres pg_dump -U postgres -d hnue -Fc >"$target.dump.tmp"
"${compose[@]}" exec -T postgres pg_dumpall -U postgres --globals-only >"$target.roles.sql.tmp"

# A dump that cannot be listed is not a backup; keep the previous ones instead of rotating them out.
tables="$("${compose[@]}" exec -T postgres pg_restore --list <"$target.dump.tmp" | grep -c ' TABLE DATA ' || true)"
[ "$tables" -gt 0 ] || { echo "Backup không đọc lại được" >&2; exit 1; }

[ -s "$key_dir/recipient" ] || { echo "Chưa có khóa mã hóa: hãy chạy scripts/setup_backup_encryption.sh" >&2; exit 1; }
recipient="$(cat "$key_dir/recipient")"
for part in dump roles.sql; do
  gpg --homedir "$key_dir/gnupg" --batch --quiet --yes --trust-model always --recipient "$recipient" \
    --output "$target.$part.gpg.tmp" --encrypt "$target.$part.tmp"
done
mv "$target.dump.gpg.tmp" "$target.dump.gpg"
mv "$target.roles.sql.gpg.tmp" "$target.roles.sql.gpg"

ls -1t "$backup_dir"/hnue-*.dump.gpg | tail -n +"$((keep + 1))" | while read -r old; do
  rm -f "$old" "${old%.dump.gpg}.roles.sql.gpg"
done
echo "Đã backup và mã hóa $tables bảng vào $target.dump.gpg ($(du -h "$target.dump.gpg" | cut -f1))"
