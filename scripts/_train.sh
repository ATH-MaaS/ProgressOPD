#!/bin/bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOSS_MODE=${1:?missing loss mode}
shift
case "$LOSS_MODE" in
  delta_opd)       EXPERIMENT=${EXPERIMENT:-delta_opd_27b_to_4b} ;;
  reverse_kl_topk) EXPERIMENT=${EXPERIMENT:-opd_27b_to_4b} ;;
  *) echo "Unknown loss mode: $LOSS_MODE" >&2; exit 2 ;;
esac

STUDENT=${STUDENT:?path to Qwen3.5-4B}
TEACHER=${TEACHER:?path to Qwen3.8-27B}
ITEMS=${ITEMS:?training item JSON}
DATA_ROOT=${DATA_ROOT:?root of the items media paths}
WORK=${WORK:?output directory}
PARQUET=${PARQUET:-$WORK/prompts_online.parquet}
LOGGER=${LOGGER:-'["console"]'}

BATCH=64
TOTAL_STEPS=100
EPOCHS=7
SAVE_FREQ=10
LR=1e-6
TOPK=64
MAX_PROMPT=40960
MAX_RESPONSE=16384
SP_SIZE=4
ROLLOUT_TP=2
MAX_TOKEN_LEN_PER_GPU=16384
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE + 1))

export PYTHONPATH="$REPO/train/src:$REPO/verl:$REPO/eval/src${PYTHONPATH:+:$PYTHONPATH}"
export DOPD_ITEM_META="$ITEMS"
export DOPD_MEDIA_ROOT="$DATA_ROOT"
export DOPD_MAX_TURNS=16
export DOPD_TURN_CAP=2048
export DOPD_FREEZE_VISION=1
export SEARCH_CACHE_DB=${SEARCH_CACHE_DB:-$REPO/search_cache/train.db}
export VLLM_USE_V1=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600
export RAY_worker_register_timeout_seconds=600
export RAY_DEDUP_LOGS=0
unset PYTORCH_CUDA_ALLOC_CONF

cmd=(python3 -u -m verl.trainer.main_ppo
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="['$PARQUET']"
    data.val_files="['$PARQUET']"
    data.train_batch_size=$BATCH
    data.max_prompt_length=$MAX_PROMPT
    data.max_response_length=$MAX_RESPONSE
    data.filter_overlong_prompts=False
    data.dataloader_num_workers=1
    data.truncation=error
    data.image_key=images
    data.return_raw_chat=True
    data.seed=1234
    +data.mm_processor_kwargs.max_pixels=1003520
    +data.apply_chat_template_kwargs.enable_thinking=False
    reward.custom_reward_function.path="$REPO/train/src/zero_reward.py"
    reward.custom_reward_function.name=compute_score
    actor_rollout_ref.model.path="$STUDENT"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=$LR
    actor_rollout_ref.actor.optim.lr_warmup_steps=0
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.ppo_mini_batch_size=$BATCH
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$SP_SIZE
    actor_rollout_ref.actor.entropy_coeff=0.0
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN
    actor_rollout_ref.rollout.max_num_batched_tokens=32768
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image=80
    +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.video=40
    actor_rollout_ref.rollout.agent.default_agent_loop=online_tool_agent
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO/train/configs/agent_loops.yaml"
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    distillation.enabled=True
    distillation.n_gpus_per_node=0
    distillation.nnodes=1
    distillation.teacher_models.teacher_model.model_path="$TEACHER"
    distillation.teacher_models.teacher_model.inference.max_model_len=$MAX_MODEL_LEN
    distillation.distillation_loss.loss_mode="$LOSS_MODE"
    distillation.distillation_loss.topk=$TOPK
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.distillation_loss_coef=1.0
    distillation.distillation_loss.loss_max_clamp=null
    trainer.logger="$LOGGER"
    trainer.project_name=ProgressOPD
    trainer.experiment_name="$EXPERIMENT"
    trainer.n_gpus_per_node=8
    trainer.nnodes=1
    trainer.val_before_train=False
    trainer.test_freq=-1
    trainer.save_freq=$SAVE_FREQ
    trainer.max_actor_ckpt_to_keep=null
    trainer.total_epochs=$EPOCHS
    trainer.total_training_steps=$TOTAL_STEPS
    trainer.default_local_dir="$WORK/$EXPERIMENT/checkpoints"
    "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

source "$REPO/scripts/_env.sh"
mkdir -p "$WORK"
if [ ! -f "$PARQUET" ]; then
  if [ -n "${RECORDING:-}" ]; then
    SRC=(--recording "$RECORDING")
  else
    SRC=(--items "$ITEMS" --asr-cache-dir "$WORK/asr_cache")
  fi
  python3 "$REPO/train/data/build_online_prompts.py" "${SRC[@]}" --data-root "$DATA_ROOT" \
    --media-dir "$WORK/prompt_media" --out "$PARQUET"
fi

python3 - "$STUDENT" "$TEACHER" "$LOSS_MODE" "$PARQUET" <<'PY'
import sys
import pyarrow.parquet as pq

student, teacher, mode, path = sys.argv[1:]
prompts = pq.ParquetFile(path)
required = {"prompt", "tools_json", "agent_name", "extra_info", "reward_model"}
if (not prompts.metadata.num_rows or not required.issubset(prompts.schema_arrow.names)
        or set(prompts.read(columns=["agent_name"])["agent_name"].to_pylist()) != {"online_tool_agent"}):
    raise SystemExit(f"{path}: empty or incompatible prompts. Use a fresh WORK or PARQUET path to rebuild.")

import delta_patch
from verl.trainer.distillation.losses import DISTILLATION_LOSS_REGISTRY
if mode not in DISTILLATION_LOSS_REGISTRY:
    raise SystemExit(f"{mode} did not register")
import qwen35
print("preflight:", qwen35.preflight(student, teacher))
import agent_loop_online
from config_loader import missing_keys
missing = missing_keys()
if mode == delta_patch.BASELINE_MODE:
    missing = [key for key in missing if not key.startswith("JUDGE_")]
if missing:
    raise SystemExit(f"unset: {missing}")
PY

exec "${cmd[@]}"
