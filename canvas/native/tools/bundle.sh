#!/bin/bash
# Fill App/bundle/ (not in git) for the kairos app build:
#   ui/      the web app's vite build (canvas/web/app), without the weights (the app downloads those) and
#            without the WASM packages (the native app does not use them)
#   coreml/  the Core ML exports of Mimi's conv stacks (tools/export_coreml_mimi.py: fp16 and fp32)
#
#   tools/bundle.sh <coreml export dir>        (needs node + npm on PATH; builds in a temporary copy)
# MIT license.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
WEB=$HERE/../web
COREML=${1:?usage: tools/bundle.sh <coreml export dir>}
OUT=$HERE/App/bundle
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/app" "$WORK/gpu"
rsync -a --exclude node_modules --exclude telemetry.jsonl --exclude dist --exclude public/assets "$WEB/app/" "$WORK/app/"
rsync -a "$WEB/gpu/" "$WORK/gpu/"
(cd "$WORK/app" && npm install --no-audit --no-fund --silent && npx tsc --noEmit && npx vite build --logLevel warn)
mkdir -p "$OUT"
rsync -a --delete --exclude pkg --exclude og.png "$WORK/app/dist/" "$OUT/ui/"
cp "$WEB/app/LICENSE.txt" "$OUT/ui/" 2>/dev/null || true
mkdir -p "$OUT/coreml"
for m in mimi_enc mimi_dec mimi_enc32 mimi_dec32; do
  [ -d "$COREML/$m.mlpackage" ] && rsync -a --delete "$COREML/$m.mlpackage/" "$OUT/coreml/$m.mlpackage/"
done
du -sh "$OUT/ui" "$OUT/coreml"
