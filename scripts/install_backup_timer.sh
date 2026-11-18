#!/usr/bin/env bash
# Install the daily database backup as a systemd user timer. Safe to run again.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
units="$HOME/.config/systemd/user"
mkdir -p "$units"
cat >"$units/hnue-db-backup.service" <<EOF
[Unit]
Description=HNUE advisor database backup

[Service]
Type=oneshot
WorkingDirectory=$repo
ExecStart=/usr/bin/env bash $repo/scripts/backup_database.sh
EOF
cat >"$units/hnue-db-backup.timer" <<'EOF'
[Unit]
Description=Daily HNUE advisor database backup

[Timer]
OnCalendar=*-*-* 02:30:00
RandomizedDelaySec=10min
Persistent=true

[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now hnue-db-backup.timer
systemctl --user list-timers hnue-db-backup.timer --no-pager
