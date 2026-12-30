#!/bin/bash
# Sourced by both launchers. Only load a trusted, local shell file.
set +x
if [[ -f "$REPO/.eval_env" ]]; then
  set -a
  source "$REPO/.eval_env"
  set +a
fi

# Support the public launchers' previous environment variables.
export JUDGE_API_KEY=${JUDGE_API_KEY:-${OMNIGAIA_JUDGE_API_KEY:-}}
export JUDGE_BASE_URL=${JUDGE_BASE_URL:-${OMNIGAIA_JUDGE_BASE_URL:-}}
export JUDGE_MODEL=${JUDGE_MODEL:-${OMNIGAIA_JUDGE_MODEL:-}}
export SERPER_API_KEY=${SERPER_API_KEY:-${OMNIGAIA_SERPER_API_KEY:-}}
export FIRECRAWL_API_KEY=${FIRECRAWL_API_KEY:-${OMNIGAIA_FIRECRAWL_API_KEY:-}}
export DASHSCOPE_API_KEY=${OMNIGAIA_ASR_API_KEY:-${DASHSCOPE_API_KEY:-}}
