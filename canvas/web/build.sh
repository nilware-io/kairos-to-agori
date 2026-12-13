#!/bin/bash
# Build the canvas browser demo:  canvas/web/build.sh [checkpoint] [out_dir]
set -euo pipefail
cd "$(dirname "$0")"
CKPT=${1:-../../runs/canvas1/ckpt_best.pt}
OUT=${2:-www}
export PATH="$HOME/.cargo/bin:$PATH"
(cd engine && cargo build --release --target wasm32-unknown-unknown --lib)
wasm-bindgen --target web --out-dir www/pkg engine/target/wasm32-unknown-unknown/release/kairos_wasm.wasm
../../.venv/bin/python export_weights.py --ckpt "$CKPT" --out www/assets
echo "done. serve with:  .venv/bin/python canvas/web/serve.py"
