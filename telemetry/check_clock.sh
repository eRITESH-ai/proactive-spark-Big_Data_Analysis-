#!/usr/bin/env bash
set -euo pipefail

echo "=== Clock & NTP status ==="
date -u +"UTC: %Y-%m-%dT%H:%M:%S.%3NZ (epoch_ms=%s%3N)"
if command -v chronyc >/dev/null 2>&1; then
  chronyc tracking || true
elif command -v timedatectl >/dev/null 2>&1; then
  timedatectl status 2>/dev/null || true
else
  echo "Note: single-node WSL2 shares one kernel clock; install chrony when moving to two physical laptops."
fi
