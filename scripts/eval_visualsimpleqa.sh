#!/bin/bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO/scripts/_vllm.sh"

MODEL=${MODEL:?merged checkpoint directory}
ITEMS=${ITEMS:?VisualSimpleQA item JSON}
DATA_ROOT=${DATA_ROOT:?root of the items media paths}
OUT=${OUT:?output directory}
NAME=${NAME:-$(basename "$MODEL")}
RUNS=${RUNS:-4}

serve_and_eval "$MODEL" "$NAME" "$ITEMS" "$DATA_ROOT" "$OUT" "$RUNS"
