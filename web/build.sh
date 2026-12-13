#!/bin/bash
# Build the browser demo:  web/build.sh [checkpoint]   (default runs/poc1/ckpt_last.pt)
# Needs: rustup target wasm32-unknown-unknown, wasm-bindgen-cli 0.2.130 (cargo install).
set -euo pipefail
cd "$(dirname "$0")"
CKPT=${1:-../runs/poc1/ckpt_last.pt}
export PATH="$HOME/.cargo/bin:$PATH"

(cd engine && cargo build --release --target wasm32-unknown-unknown --lib)
wasm-bindgen --target web --out-dir www/pkg engine/target/wasm32-unknown-unknown/release/kairos_wasm.wasm
../.venv/bin/python export_weights.py --ckpt "$CKPT" --out www/assets
echo "done. serve with:  .venv/bin/python web/serve.py"
