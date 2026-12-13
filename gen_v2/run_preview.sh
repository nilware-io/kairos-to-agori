#!/bin/bash
# finish the preview: wait for synth, then (check -> re-synth bad lines) x2 -> check -> mix
cd "$(dirname "$0")/.."
# (synth stages are run before this script)
for round in 1 2; do
  .venv/bin/python gen_v2/render.py --stage check 2>&1 | grep -E "^(voxcpm|zonos):"
  tts_eval/venv_voxcpm/bin/python gen_v2/render.py --stage synth --channel model --engine voxcpm 2>&1 | grep "synthesized" &
  tts_eval/venv_zonos/bin/python gen_v2/render.py --stage synth --channel user --engine zonos 2>&1 | grep "synthesized" &
  wait
done
.venv/bin/python gen_v2/render.py --stage check 2>&1 | grep -E "^(voxcpm|zonos):"
.venv/bin/python gen_v2/render.py --stage mix 2>&1 | grep -E "^(child|story)|Error|missing" | command tail -n 70
