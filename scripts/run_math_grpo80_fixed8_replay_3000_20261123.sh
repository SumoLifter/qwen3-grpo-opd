#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || ( $1 != math && $1 != code ) ]]; then
  echo "usage: bash scripts/run_math_grpo80_fixed8_replay_3000_20261123.sh {math|code}" >&2
  exit 2
fi

domain=$1
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
train_files=${GRPO_TRAIN_FILES:-"$root/data/grpo_smoke/$domain/train.parquet"}
val_files=${GRPO_VAL_FILES:-"$root/data/grpo_smoke/$domain/validation.parquet"}
python=${MOPD_PYTHON:-$(command -v python)}
cuda_home=${MOPD_CUDA_HOME:-/usr/local/cuda}
model_dtype=${GRPO_MODEL_DTYPE:-float16}
actor_dtype=${GRPO_ACTOR_DTYPE:-float32}
actor_optimizer=${GRPO_ACTOR_OPTIMIZER:-adafactor}
muon_lr=${GRPO_MUON_LR:-0.02}
fsdp_strategy=${GRPO_FSDP_STRATEGY:-fsdp}
model_path=${GRPO_MODEL_PATH:-"$root/outputs/grpo-smoke-init"}
out=${GRPO_OUTPUT_DIR:-"$root/outputs/grpo-smoke-$domain"}
response_length=${GRPO_RESPONSE_LENGTH:-256}
train_batch_size=${GRPO_TRAIN_BATCH_SIZE:-2}
rollout_n=${GRPO_ROLLOUT_N:-2}
code_reward_mode=${GRPO_CODE_REWARD_MODE:-binary}
total_steps=${GRPO_TOTAL_STEPS:-1}
test_freq=${GRPO_TEST_FREQ:-5}
save_freq=${GRPO_SAVE_FREQ:-5}
val_batch=${GRPO_VAL_BATCH:-32}
# Performance knobs (V100 32G: multi-GPU + offload off is the fast path;
# defaults preserve the proven single-GPU smoke configuration).
n_gpus=${GRPO_GPUS:-1}
offload=${GRPO_OFFLOAD:-True}
micro_batch=${GRPO_MICRO_BATCH:-1}
gpu_util=${GRPO_GPU_UTIL:-0.65}
batched_tokens=${GRPO_BATCHED_TOKENS:-$((1024 + response_length))}
max_num_seqs=${GRPO_MAX_NUM_SEQS:-1}
# V100: cudagraph verified working (prefix still SDPA); keep eager default for smoke.
enforce_eager=${GRPO_ENFORCE_EAGER:-True}
# verl 0.4.1 asserts not(enforce_eager=False and free_cache_engine=True);
# turning CUDA graph on therefore requires freeing nothing between rollout and update.
free_cache_engine=${GRPO_FREE_CACHE_ENGINE:-True}
ray_cpus=${GRPO_RAY_CPUS:-32}
max_ckpts_to_keep=${GRPO_MAX_CKPTS_TO_KEEP:-1}
resume_mode=${GRPO_RESUME_MODE:-disable}
experiment_name=${GRPO_EXPERIMENT_NAME:-grpo_smoke_$domain}
log_name=${GRPO_LOG_NAME:-train.log}
status_name=${GRPO_STATUS_NAME:-run_status.txt}
gpu_log_name=${GRPO_GPU_LOG_NAME:-gpu_samples.csv}
save_contents="['model','extra']"
if [[ ${GRPO_SAVE_OPTIMIZER:-0} == 1 ]]; then
  save_contents="['model','optimizer','extra']"
fi
resume_args=()
if [[ $resume_mode == resume_path ]]; then
  resume_args=(trainer.resume_from_path="${GRPO_RESUME_FROM_PATH:?GRPO_RESUME_FROM_PATH is required}")
fi
mkdir -p "$out"

export PATH="$(dirname "$python"):$cuda_home/bin:${cuda_home}/nvvm/bin:$PATH"
export CUDA_HOME=$cuda_home
export LD_LIBRARY_PATH="$(dirname "$python")/../lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root:${PYTHONPATH:-}"
export RAY_TMPDIR=${RAY_TMPDIR:-${TMPDIR:-/tmp}/mopd-ray}
# V100 (sm_70) is unsupported by the vLLM V1 engine; V0 is required.
export VLLM_USE_V1=${VLLM_USE_V1:-0}

test ! -e "$out/$log_name" || { echo "Refusing existing log/output directory" >&2; exit 2; }
: > "$out/$log_name"
: > "$out/$gpu_log_name"
(
  while true; do
    nvidia-smi --query-gpu=timestamp,index,memory.total,memory.used,utilization.gpu,power.draw --format=csv,noheader >> "$out/$gpu_log_name"
    sleep 5
  done
) &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

start=$(date +%s)
set +e
"$python" -u -m qwen3_mopd.math_grpo80_fixed8_replay_3000_20261123.main \
  algorithm.adv_estimator=grpo \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.train_batch_size="$train_batch_size" data.val_batch_size="$val_batch" \
  data.max_prompt_length=1024 data.max_response_length="$response_length" \
  data.filter_overlong_prompts=True data.truncation=error data.shuffle=False \
  actor_rollout_ref.model.path="$model_path" \
  actor_rollout_ref.model.use_shm=False \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr="${GRPO_LR:-1e-6}" \
  +actor_rollout_ref.actor.optim.optimizer="$actor_optimizer" \
  +actor_rollout_ref.actor.optim.muon_lr="$muon_lr" \
  actor_rollout_ref.actor.strategy="$fsdp_strategy" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$train_batch_size" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro_batch" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="${GRPO_KL:-0.001}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_torch_compile=False \
  +actor_rollout_ref.actor.fsdp_config.model_dtype="$actor_dtype" \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
  actor_rollout_ref.actor.fsdp_config.param_offload="$offload" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$offload" \
  actor_rollout_ref.actor.checkpoint.save_contents="$save_contents" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$micro_batch" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.dtype="$model_dtype" \
  actor_rollout_ref.rollout.gpu_memory_utilization="$gpu_util" \
  actor_rollout_ref.rollout.n="$rollout_n" \
  actor_rollout_ref.rollout.max_model_len=$((1024 + response_length)) \
  actor_rollout_ref.rollout.max_num_batched_tokens="$batched_tokens" \
  actor_rollout_ref.rollout.max_num_seqs="$max_num_seqs" \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enforce_eager="$enforce_eager" \
  actor_rollout_ref.rollout.free_cache_engine="$free_cache_engine" \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$micro_batch" \
  actor_rollout_ref.ref.fsdp_config.param_offload="$offload" \
  algorithm.use_kl_in_reward=False \
  custom_reward_function.path="$root/qwen3_mopd/ordered_reward.py" \
  custom_reward_function.name=compute_score \
  +custom_reward_function.reward_kwargs.code_reward_mode="$code_reward_mode" \
  trainer.critic_warmup=0 trainer.logger=['console'] \
  trainer.project_name=qwen3_mopd trainer.experiment_name="$experiment_name" \
  trainer.n_gpus_per_node="$n_gpus" trainer.nnodes=1 \
  trainer.save_freq="$save_freq" trainer.test_freq="$test_freq" \
  trainer.total_epochs=1 trainer.total_training_steps="$total_steps" \
  trainer.val_before_train=True trainer.balance_batch=False reward_model.launch_reward_fn_async=False actor_rollout_ref.actor.loss_agg_mode=token-mean trainer.resume_mode="$resume_mode" \
  "${resume_args[@]}" \
  +trainer.dynamic_sampling="${ABL_DYNAMIC:-False}" +trainer.overlong_filtering="${ABL_OVERLONG:-False}" +trainer.max_candidate_batches=4 +trainer.max_wall_seconds="${ABL_WALL_SECONDS:-4500}" +trainer.max_rollout_tokens="${ABL_TOKEN_BUDGET:-6000000}" \
  trainer.default_local_dir="$out/checkpoints" \
  trainer.max_actor_ckpt_to_keep="$max_ckpts_to_keep" \
  trainer.rollout_data_dir="$out/rollouts" \
  trainer.validation_data_dir="$out/validation" \
  +trainer.reset_stage_data="${ORDERED_RESET_STAGE_DATA:-False}"   +trainer.ordered_step_offset="${ORDERED_STEP_OFFSET:-0}"   +data.dataloader_num_workers=0 data.validation_shuffle=False   actor_rollout_ref.rollout.val_kwargs.temperature=0.0   actor_rollout_ref.rollout.val_kwargs.do_sample=False   ray_init.num_cpus="$ray_cpus" "${@:2}" > "$out/$log_name" 2>&1
status=$?
set -e
end=$(date +%s)
printf 'exit_code=%s\nstart_epoch=%s\nend_epoch=%s\nwall_seconds=%s\n' \
  "$status" "$start" "$end" "$((end-start))" > "$out/$status_name"
exit "$status"
