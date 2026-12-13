#!/bin/bash
# Build the app (Vite on the Windows side, as the dev server) and publish it to the web server with rsync:
# only changed files travel; files not in the build are removed from the target folder.
#
#   ./deploy.sh                    # -> ornio:/var/www/html/kairos-canvas2/  (https://ornio.nilware.io/kairos-canvas2/)
#   ./deploy.sh kairos-canvas3     # another folder on the same server
#   NO_BUILD=1 ./deploy.sh         # publish the last build as is
#   DRY=1 ./deploy.sh              # show what would change
# Also refreshes the local copies dist/kairos-<name> and %USERPROFILE%\<name>. MIT license.
set -euo pipefail
NAME=${1:-kairos-canvas2}
HOST=${DEPLOY_HOST:-ornio}
ROOT=${DEPLOY_ROOT:-/var/www/html}
URL=${DEPLOY_URL:-https://ornio.nilware.io}
HERE=$(cd "$(dirname "$0")" && pwd)
WINUSER=${WINUSER:-$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')}   # Windows user (dev server side)
WIN=/mnt/c/Users/$WINUSER/kairos-app
DIST=$WIN/app/dist

if [ -z "${NO_BUILD:-}" ]; then
  rsync -a --delete --exclude node_modules --exclude telemetry.jsonl --exclude dist "$HERE/" "$WIN/app/"
  rsync -a --delete "$HERE/../gpu/" "$WIN/gpu/"
  (cd /mnt/c && cmd.exe /c "cd /d %USERPROFILE%\\kairos-app\\app && npm run build" 2>&1) | grep -E "error|built in" || { echo "build failed"; exit 1; }
fi
cp "$HERE/LICENSE.txt" "$DIST/"
[ -f "$DIST/index.html" ] && ls "$DIST"/assets/mimi*.safetensors >/dev/null 2>&1 || { echo "incomplete build in $DIST"; exit 1; }
# weights -> <name>.<sha256>.safetensors + assets/manifest.json (cacheable forever; see kairos-cache.conf)
python3 "$HERE/hash_assets.py" "$DIST"

OPTS=(-rl --checksum --delete --chmod=D755,F644 --rsync-path="sudo rsync" --info=stats1)
[ -n "${DRY:-}" ] && OPTS+=(--dry-run --itemize-changes)
ssh "$HOST" "sudo mkdir -p '$ROOT/$NAME'"
rsync "${OPTS[@]}" -e ssh "$DIST/" "$HOST:$ROOT/$NAME/"
[ -n "${DRY:-}" ] && exit 0
ssh "$HOST" "sudo chown -R root:root '$ROOT/$NAME'"

# local mirrors (scp source, archive)
rsync -a --delete "$DIST/" "$HERE/../../../dist/$NAME/"
rsync -a --delete "$DIST/" "/mnt/c/Users/$WINUSER/$NAME/"

# smoke check: page, entry script, worker, a model file
js=$(grep -o 'src="./app/[^"]*"' "$DIST/index.html" | sed 's/src=".\///; s/"//')
w=$(python3 -c "import json; print('assets/' + json.load(open('$DIST/assets/manifest.json'))['files']['mimi.safetensors']['file'])")
cc=$(curl -sI "$URL/$NAME/$w" | grep -i '^cache-control' | tr -d '\r')
echo "weights: $w  [$cc]"
for f in "" "$js" assets/manifest.json assets/canvas2/model.json og.png worklet.js; do
  code=$(curl -s -o /dev/null -w "%{http_code} %{content_type}" "$URL/$NAME/$f")
  echo "$code  /$NAME/$f"
  case "$code" in 200*) ;; *) echo "DEPLOY CHECK FAILED"; exit 1;; esac
done
echo "deployed: $URL/$NAME/"
