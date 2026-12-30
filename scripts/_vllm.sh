#!/bin/bash

PORT=${PORT:-8000}
GPUS=${GPUS:-0,1,2,3}
TP=${TP:-4}

serve_and_eval() {
  # The harness runs from eval/, so resolve paths before changing directories.
  local n model items media out
  model=$(cd "$1" && pwd)
  items=$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$3")
  media=$(cd "$4" && pwd)
  out=$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$5")
  n=$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$items")
  local serve=(python3 -m vllm.entrypoints.openai.api_server
    --model "$model" --served-model-name "$2" --host 127.0.0.1 --port "$PORT"
    --tensor-parallel-size "$TP" --max-model-len 131072 --max-num-seqs 64
    --limit-mm-per-prompt '{"image": 80}'
    --mm-processor-kwargs '{"max_pixels": 1003520}'
    --media-io-kwargs '{"video": {"num_frames": 32}}'
    --max-num-batched-tokens 65536
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml
    --enable-prefix-caching --gpu-memory-utilization 0.92)
  local harness=(python3 -u src/run_base_agent.py
    --input_file "$items" --data_root "$media" --output_dir "$out"
    --api_base_url "http://127.0.0.1:$PORT/v1" --api_key EMPTY --model_name "$2"
    --max_action_limit 50 --temperature 0.7 --concurrent_limit 60
    --transient_retries 16 --transient_wait_max 30)
  local cmd=(python3 "$REPO/scripts/supervise.py" --port "$PORT" --gpus "$GPUS" --served "$2"
    --out "$out" --workdir "$REPO/eval" --runs "$6" --expected "$n"
    -- "${serve[@]}" -- "${harness[@]}")
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return
  fi
  source "$REPO/scripts/_env.sh"
  export SEARCH_CACHE_DB=${SEARCH_CACHE_DB:-$REPO/search_cache/eval.db}
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-300}
  exec "${cmd[@]}"
}
