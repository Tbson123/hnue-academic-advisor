#!/usr/bin/env bash
# Create the key that encrypts database backups. Run once; the passphrase is asked for here and never stored.
# Daily backups only use the public key, so the passphrase is needed only to restore.
set -euo pipefail
config="${HNUE_BACKUP_KEY_DIR:-$HOME/.config/hnue-backup}"
backup_dir="${HNUE_BACKUP_DIR:-$HOME/hnue-backups}"
home="$config/gnupg"
[ ! -e "$config/recipient" ] || { echo "Khóa mã hóa backup đã tồn tại" >&2; exit 1; }
umask 077
mkdir -p "$home" "$backup_dir"
chmod 700 "$config" "$home" "$backup_dir"
if [ -t 0 ]; then
  read -rsp "Mật khẩu mã hóa backup: " passphrase; echo
  read -rsp "Nhập lại mật khẩu: " again; echo
  [ "$passphrase" = "$again" ] || { echo "Hai lần nhập không khớp" >&2; exit 1; }
else
  IFS= read -r passphrase || true
fi
[ -n "$passphrase" ] || { echo "Mật khẩu không được để trống" >&2; exit 1; }
trap 'gpgconf --homedir "$home" --kill gpg-agent 2>/dev/null || true' EXIT
gpg_key() { printf '%s' "$passphrase" | gpg --homedir "$home" --batch --quiet --pinentry-mode loopback --passphrase-fd 0 "$@"; }
gpg_key --quick-generate-key "HNUE Advisor Backup" future-default default never
fingerprint="$(gpg --homedir "$home" --batch --with-colons --list-keys | awk -F: '/^fpr:/{print $10; exit}')"
gpg_key --armor --output "$backup_dir/backup-private-key.asc" --export-secret-keys "$fingerprint"
printf '%s\n' "$fingerprint" >"$config/recipient"
echo "Đã tạo khóa mã hóa backup. Khóa riêng đã được bảo vệ bằng mật khẩu: $backup_dir/backup-private-key.asc"
