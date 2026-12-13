#!/bin/bash
# Unattended pipeline: wait for dialogue generation -> TTS + Mimi (sharded) -> merge -> train.
# Start detached:   nohup ./run_pipeline.sh > pipeline.log 2>&1 &
# Watch:            tail -f pipeline.log      (per-shard detail: logs/prep*.log, training: logs/train.log)
# Each stage skips itself if its output already exists, so rerunning resumes.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
N_EPISODES=${N_EPISODES:-30000}
SHARDS=${SHARDS:-3}
DATA=${DATA:-data}
RUN=${RUN:-runs/poc1}
STEPS=${STEPS:-20000}
mkdir -p logs
export MALLOC_ARENA_MAX=2   # many asyncio/onnx threads -> per-thread glibc arenas bloat RSS
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%F %T')] $*"; }

# 1) dialogue generation (already running under nohup, or start it)
if ! pgrep -f "python generate_dialogues.py --out episodes.jsonl" > /dev/null; then
  have=$(wc -l < episodes.jsonl 2>/dev/null || echo 0)
  if [ "$have" -lt "$N_EPISODES" ]; then
    log "generation not running ($have/$N_EPISODES) - starting it"
    $PY generate_dialogues.py --out episodes.jsonl --n "$N_EPISODES" --max_seconds 72 >> generate.log 2>&1 &
  fi
fi
while pgrep -f "python generate_dialogues.py --out episodes.jsonl" > /dev/null; do
  log "waiting for generation: $(wc -l < episodes.jsonl)/$N_EPISODES episodes"
  sleep 600
done
log "generation finished: $(wc -l < episodes.jsonl) episodes"
ollama stop ilsp/llama-krikri-8b-instruct:q8_0 2>/dev/null || true   # free the GPU for TTS/Mimi/training

# 2) TTS + Mimi encoding, sharded across processes
if [ ! -f "$DATA/meta.json" ]; then
  log "data prep: $SHARDS shards"
  pids=()
  for i in $(seq 0 $((SHARDS - 1))); do
    if [ -f "$DATA/shard$(printf %02d "$i")/meta.json" ]; then continue; fi   # shard already done
    $PY prepare_data.py --input episodes.jsonl --out_dir "$DATA" --no_cache \
      --num_shards "$SHARDS" --shard "$i" --gpu_mem_frac 0.25 \
      --user_voices piper:voices/el_GR-rapunzelina-low.onnx mms:ell > "logs/prep$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { log "a shard failed - see logs/prep*.log"; exit 1; }; done
  $PY prepare_data.py --merge --out_dir "$DATA"
  log "data prep done"
else
  log "data prep already done ($DATA/meta.json)"
fi

# 3) training
if [ -f "$RUN/ckpt_last.pt" ]; then
  log "resuming training in $RUN"
  $PY train.py --data_dir "$DATA" --out_dir "$RUN" --resume --max_steps "$STEPS" --eval_every 1000 --save_every 1000 > >(tee -a logs/train.log) 2>&1
else
  log "training -> $RUN ($STEPS steps)"
  $PY train.py --data_dir "$DATA" --out_dir "$RUN" --batch_size 16 --max_steps "$STEPS" \
    --eval_every 1000 --save_every 1000 > >(tee -a logs/train.log) 2>&1
fi
log "pipeline finished. Best checkpoint: $RUN/ckpt_best.pt"
log "try it:  $PY infer_live.py --ckpt $RUN/ckpt_best.pt --input_wav <user.wav> --out_wav dialog.wav"
