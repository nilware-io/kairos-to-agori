#!/bin/bash
# Big v2 text batch, resumable, in chunks:
#   Qwen3 (hs-apu128-1) writes -> local Krikri edits language -> gpt-oss (hs-apu128-1) judges -> kept file
# usage: gen_v2/run_batch.sh <target_daily> <target_story>
cd "$(dirname "$0")/.."
[ -f .env.local ] && . ./.env.local          # local settings (not in git): KAIROS_LLM_URL
TARGET_D=${1:-4000}; TARGET_S=${2:-600}; CHUNK=200
API="--api openai --base_url ${KAIROS_LLM_URL:-http://localhost:1234/v1} --model qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive"
ED="--editor_model ilsp/llama-krikri-8b-instruct:q8_0"
count() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
while [ "$(count gen_v2/v2_daily.jsonl)" -lt "$TARGET_D" ]; do
  .venv/bin/python gen_v2/generate_child.py $API $ED --n $CHUNK --concurrency 4 --seed 7 --out gen_v2/v2_daily.jsonl 2>&1 | grep "^ok"
  .venv/bin/python -u gen_v2/judge.py dialogues --models gpt-oss-120b --files v2=gen_v2/v2_daily.jsonl --n 100000 \
      --concurrency 4 --out gen_v2/v2_daily_kept.jsonl 2>&1 | grep -E "kept|^v2 "
  echo "$(date +%H:%M) daily $(count gen_v2/v2_daily.jsonl) generated, $(count gen_v2/v2_daily_kept.jsonl) kept"
done
while [ "$(count gen_v2/v2_story.jsonl)" -lt "$TARGET_S" ]; do
  .venv/bin/python gen_v2/generate_child.py $API --kind story --n $CHUNK --concurrency 4 --seed 7 --out gen_v2/v2_story.jsonl 2>&1 | grep "^ok"
  echo "$(date +%H:%M) story $(count gen_v2/v2_story.jsonl)"
done
curl -s localhost:11434/api/generate -d '{"model":"ilsp/llama-krikri-8b-instruct:q8_0","keep_alive":0}' >/dev/null
echo BATCH_DONE
