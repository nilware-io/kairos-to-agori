#!/bin/bash
# Mirror app/ and gpu/ to the Windows side (where the Vite dev server runs) once a second; Vite
# there picks up the changes and hot-reloads. Usage: ./sync_windows.sh [dest]
WINUSER=${WINUSER:-$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')}   # Windows user (dev server side)
DEST=${1:-/mnt/c/Users/$WINUSER/kairos-app}
SRC=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$DEST"
while true; do
  rsync -a --delete --exclude node_modules --exclude telemetry.jsonl --exclude dist "$SRC/app/" "$DEST/app/"
  rsync -a --delete "$SRC/gpu/" "$DEST/gpu/"
  sleep 1
done
