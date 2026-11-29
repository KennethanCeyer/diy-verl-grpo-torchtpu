#!/usr/bin/env bash
# Custom VeRL V1 GRPO on TorchTPU recipe for Grammatical & Writing Alignment.
#
# Stack (matches verl/examples/tpu/grpo + verl-hardware-plugin):
#   - Trainer : TorchTitan SimpleFSDP + Splash Attention + per-block torch.compile
#   - Rollout : vLLM-TorchTPU (Pallas paged attention, separate_async overlap)
#   - Sync    : tpu-sync P2P resharding (or ray-plasma-store for ablation)
#   - Reward  : Multi-objective syntactic/grammatical/fluency reward (rewards/writing_reward.py)
#
# Presets:
#   MODEL_SIZE=0.6B (default) -> 2 x v6e-1 slices (1 trainer chip + 1 rollout chip)
#   MODEL_SIZE=1.7B | 4B      -> 2 x v6e-4 slices (4 trainer chips + 4 rollout chips)

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_SIZE="${MODEL_SIZE:-gemma3-1b}"
REWARD_MODE="${VERL_REWARD_MODE:-verifiable_gated}"
CHECKPOINT_BACKEND="${CHECKPOINT_BACKEND:-tpu-sync}"
VERIFY_PARITY="${VERIFY_PARITY:-norm}"
SEED="${SEED:-42}"

case "${MODEL_SIZE,,}" in
  gemma3-1b|1b)
    DEFAULT_MODEL_PATH="${HOME}/models/gemma-3-1b-it"
    N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-1}"
    N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-1}"
    TRAIN_BSZ="${TRAIN_BSZ:-8}"
    MINI_BSZ="${MINI_BSZ:-8}"
    MICRO_BSZ="${MICRO_BSZ:-4}"
    ROLLOUT_N="${ROLLOUT_N:-8}"
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-384}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-256}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
    PAD_BUCKET="${PAD_BUCKET:-512}"
    TOTAL_STEPS="${TOTAL_STEPS:-60}"
    SAVE_FREQ="${SAVE_FREQ:-60}"
    TEST_FREQ="${TEST_FREQ:-15}"
    LR="${LR:-1.5e-6}"
    FUSE_QKV="False"
    ;;
  0.6b)
    DEFAULT_MODEL_PATH="${HOME}/models/Qwen3-0.6B"
    N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-1}"
    N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-1}"
    TRAIN_BSZ="${TRAIN_BSZ:-8}"
    MINI_BSZ="${MINI_BSZ:-8}"
    MICRO_BSZ="${MICRO_BSZ:-4}"
    ROLLOUT_N="${ROLLOUT_N:-8}"
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-384}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-256}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
    PAD_BUCKET="${PAD_BUCKET:-512}"
    TOTAL_STEPS="${TOTAL_STEPS:-60}"
    SAVE_FREQ="${SAVE_FREQ:-60}"
    TEST_FREQ="${TEST_FREQ:-15}"
    LR="${LR:-1.5e-6}"
    FUSE_QKV="True"
    ;;
  1.7b|4b)
    DEFAULT_MODEL_PATH="${HOME}/models/Qwen3-${MODEL_SIZE^^}"
    N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-4}"
    N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-4}"
    TRAIN_BSZ="${TRAIN_BSZ:-32}"
    MINI_BSZ="${MINI_BSZ:-32}"
    MICRO_BSZ="${MICRO_BSZ:-2}"
    ROLLOUT_N="${ROLLOUT_N:-8}"
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-512}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
    PAD_BUCKET="${PAD_BUCKET:-512}"
    TOTAL_STEPS="${TOTAL_STEPS:-100}"
    SAVE_FREQ="${SAVE_FREQ:-100}"
    TEST_FREQ="${TEST_FREQ:-20}"
    LR="${LR:-2e-6}"
    FUSE_QKV="True"
    ;;
  8b)
    DEFAULT_MODEL_PATH="${HOME}/models/Qwen3-8B"
    N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
    N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
    TRAIN_BSZ="${TRAIN_BSZ:-64}"
    MINI_BSZ="${MINI_BSZ:-64}"
    MICRO_BSZ="${MICRO_BSZ:-2}"
    ROLLOUT_N="${ROLLOUT_N:-8}"
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-512}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
    PAD_BUCKET="${PAD_BUCKET:-512}"
    TOTAL_STEPS="${TOTAL_STEPS:-250}"
    SAVE_FREQ="${SAVE_FREQ:-250}"
    TEST_FREQ="${TEST_FREQ:-50}"
    LR="${LR:-1.5e-6}"
    FUSE_QKV="True"
    ;;
  *)
    echo "Unsupported MODEL_SIZE=${MODEL_SIZE}. Choose gemma3-1b, 0.6B, 1.7B, 4B, or 8B." >&2
    exit 1
    ;;
esac

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/generated/coedit}"
TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/train.parquet}"
VAL_FILE="${VAL_FILE:-${DATA_DIR}/test.parquet}"
REWARD_PATH="${REWARD_PATH:-${REPO_ROOT}/rewards/writing_reward.py}"

MAX_MODEL_LEN="$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))"
MIN_TOKEN_LEN="$((MICRO_BSZ * MAX_MODEL_LEN))"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-$(( MIN_TOKEN_LEN > 4096 ? MIN_TOKEN_LEN : 4096 ))}"

EXP_NAME="${EXPERIMENT_NAME:-writing_grpo_${MODEL_SIZE,,}_${REWARD_MODE}_${CHECKPOINT_BACKEND}}"
LOG_ROOT="${LOG_ROOT:-${HOME}/verl_runs/${EXP_NAME}}"
CKPT_DIR="${CKPT_DIR:-${HOME}/verl_checkpoints/${EXP_NAME}}"
mkdir -p "${LOG_ROOT}" "${CKPT_DIR}"

source "${HOME}/venvs/torchtpu/bin/activate"
export PYTHONPATH="${HOME}/src/torchtitan:${HOME}/diy-verl-grpo-torchtpu:${PYTHONPATH:-}"
export VERL_PLATFORM=tpu
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin,plugins.gemma3_torchtitan_tpu
export VERL_REWARD_MODE="${REWARD_MODE}"
export VERL_TPU_VLLM_ATTN_FP32_STATS=1
export VERL_TPU_TIMELINE="${VERL_TPU_TIMELINE:-1}"
export VERL_LOGGING_LEVEL=INFO
export SAGEMAKER_CONTAINER_LOG_LEVEL=INFO
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
export RAY_memory_monitor_refresh_ms=0
export RAY_memory_usage_threshold=0.99
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_use_enhanced_launch_barrier=false --xla_tpu_bf16_emission_mode=PROMOTE_F32}"

REWARD_FN="compute_score_verifiable_gated"
case "${REWARD_MODE,,}" in
  grammar_only) REWARD_FN="compute_score_grammar_only" ;;
  heuristic_gated|multi_objective) REWARD_FN="compute_score_heuristic_gated" ;;
  verifiable_gated|verifiable) REWARD_FN="compute_score_verifiable_gated" ;;
  neural_hybrid|neural)
    REWARD_PATH="${REPO_ROOT}/rewards/neural_reward.py"
    REWARD_FN="compute_score_neural_hybrid"
    ;;
esac

EXTRA_OVERRIDES=()
if [[ "${CHECKPOINT_BACKEND}" == "tpu-sync" && -n "${VERIFY_PARITY}" ]]; then
  EXTRA_OVERRIDES+=("++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity=${VERIFY_PARITY}")
fi

python3 -m verl.trainer.main_ppo \
  trainer.v1.trainer_mode=separate_async \
  trainer.v1.separate_async.num_warmup_batches=1 \
  trainer.v1.separate_async.parameter_sync_step=1 \
  transfer_queue.enable=True \
  transfer_queue.backend.SimpleStorage.total_storage_size=100000 \
  model_engine=torchtitan \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.rollout_correction.bypass_mode=True \
  algorithm.rollout_correction.loss_type=ppo_clip \
  algorithm.rollout_correction.rollout_is=token \
  algorithm.rollout_correction.rollout_is_threshold=3.0 \
  algorithm.rollout_correction.rollout_is_batch_normalize=False \
  algorithm.rollout_correction.rollout_rs=null \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_batch_size="${TRAIN_BSZ}" \
  data.val_batch_size=16 \
  data.val_max_samples=64 \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESPONSE_LEN}" \
  +data.max_length="${MAX_TOKEN_LEN_PER_GPU}" \
  +data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  +data.pad_mode=no_padding \
  data.dataloader_num_workers=0 \
  data.seed="${SEED}" \
  actor_rollout_ref.actor.strategy=torchtitan \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.use_torch_compile=True \
  actor_rollout_ref.actor.torchtitan.use_torch_compile=True \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_splash_attention=True \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.tpu_eager_mode=DEFER_AND_FUSE \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_simple_fsdp=True \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.fuse_qkv="${FUSE_QKV}" \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_fused_linear_cross_entropy=True \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
  actor_rollout_ref.actor.optim.decay_type=cosine \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BSZ}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BSZ}" \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.actor.data_loader_seed="${SEED}" \
  actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
  '+actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}' \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.actor.clip_ratio_c=3.0 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.005 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.checkpoint.save_contents="['hf_model']" \
  actor_rollout_ref.hybrid_engine=False \
  actor_rollout_ref.actor.torchtitan.seed="${SEED}" \
  actor_rollout_ref.actor.torchtitan.tensor_parallel_size=1 \
  actor_rollout_ref.actor.torchtitan.context_parallel_size=1 \
  actor_rollout_ref.actor.torchtitan.data_parallel_shard_size="${N_CHIPS_TRAINER}" \
  actor_rollout_ref.actor.torchtitan.pipeline_parallel_size=1 \
  actor_rollout_ref.actor.torchtitan.attn_type=varlen \
  actor_rollout_ref.actor.torchtitan.activation_checkpoint=full \
  actor_rollout_ref.actor.torchtitan.reshard_after_forward=always \
  actor_rollout_ref.actor.torchtitan.max_seq_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.actor.torchtitan.pad_to_length=True \
  actor_rollout_ref.actor.torchtitan.pad_to_length_bucket="${PAD_BUCKET}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BSZ}" \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.ref.torchtitan.seed="${SEED}" \
  actor_rollout_ref.ref.torchtitan.use_torch_compile=True \
  actor_rollout_ref.ref.torchtitan.max_seq_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.ref.torchtitan.pad_to_length=True \
  actor_rollout_ref.ref.torchtitan.pad_to_length_bucket="${PAD_BUCKET}" \
  +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.use_splash_attention=True \
  +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.tpu_eager_mode=DEFER_AND_FUSE \
  +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.use_simple_fsdp=True \
  +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.fuse_qkv="${FUSE_QKV}" \
  +actor_rollout_ref.ref.torchtitan.engine_kwargs.tpu.use_fused_linear_cross_entropy=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${N_CHIPS_ROLLOUT}" \
  actor_rollout_ref.rollout.data_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.seed="${SEED}" \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.seed="${SEED}" \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=True \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BSZ}" \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.rollout.checkpoint_engine.backend="${CHECKPOINT_BACKEND}" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LEN}" \
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LEN}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  reward.custom_reward_function.path="${REWARD_PATH}" \
  reward.custom_reward_function.name="${REWARD_FN}" \
  trainer.val_before_train=True \
  trainer.logger="['console','tensorboard','file']" \
  trainer.project_name="diy_verl_grpo_torchtpu" \
  trainer.experiment_name="${EXP_NAME}" \
  trainer.log_val_generations=4 \
  trainer.rollout_data_dir="${LOG_ROOT}/rollout" \
  trainer.validation_data_dir="${LOG_ROOT}/validation" \
  trainer.default_local_dir="${CKPT_DIR}" \
  hydra.run.dir="/tmp/verl_hydra/${EXP_NAME}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.resume_mode=disable \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.total_epochs=10 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node="${N_CHIPS_TRAINER}" \
  actor_rollout_ref.rollout.nnodes=1 \
  actor_rollout_ref.rollout.n_gpus_per_node="${N_CHIPS_ROLLOUT}" \
  +rollout.nnodes=1 \
  +rollout.n_gpus_per_node="${N_CHIPS_ROLLOUT}" \
  ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"} "$@"
