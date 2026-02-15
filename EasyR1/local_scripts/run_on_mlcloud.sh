#!/bin/bash
#SBATCH -J sam3_vlm_rl                          # Job name
#SBATCH --ntasks=1                               # Number of tasks
#SBATCH --cpus-per-task=48                       # CPU cores (more for Ray workers + data loading)
#SBATCH --nodes=1                                # Single node
#SBATCH --partition=h100-ferranti                # H100 partition
#SBATCH --time=3-00:00                           # Allowed runtime in D-HH:MM (3 days)
#SBATCH --gres=gpu:2                             # 2x H100 80GB (for 8B model with TP=2)
#SBATCH --mem=384GB                              # Total memory
#SBATCH --output=/weka/lensch/lhr294/SAM3_VLM/logs/sam3_vlm_rl-%j.out
#SBATCH --error=/weka/lensch/lhr294/SAM3_VLM/logs/sam3_vlm_rl-%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=valay.bundele@uni-tuebingen.de

set -x

# Diagnostic
scontrol show job $SLURM_JOB_ID
pwd
nvidia-smi

# ============================================================
# Singularity Container Setup
# ============================================================
SIF="/weka/lensch/lhr294/SAM3_VLM/easyr1.sif"

# Check if container exists
if [ ! -f "${SIF}" ]; then
    echo "ERROR: Singularity container not found at ${SIF}"
    echo "Please run: bash OneThinker/EasyR1/local_scripts/pull_singularity_container.sh"
    exit 1
fi

echo ">>> Checking for Singularity/Apptainer..."
if command -v apptainer &> /dev/null; then
    SCMD="apptainer"
    echo ">>> Found: apptainer ($(apptainer --version))"
elif command -v singularity &> /dev/null; then
    SCMD="singularity"
    echo ">>> Found: singularity ($(singularity --version))"
else
    echo "ERROR: Neither singularity nor apptainer found!"
    exit 1
fi

echo ">>> Checking for container: ${SIF}"
if [ ! -f "${SIF}" ]; then
    echo "ERROR: Container not found!"
    exit 1
fi
echo ">>> Container found: ${SIF}"

# ============================================================
# Environment variables (passed to container)
# ============================================================
export MALLOC_TRIM_THRESHOLD_=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=^docker0,lo
export DECORD_EOF_RETRY_MAX=2048001
export WANDB_API_KEY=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
export WANDB_ENTITY=valay03
export HF_HOME=/weka/lensch/lhr294/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=1

# ============================================================
# Model Configuration
# ============================================================
# Using OneThinker SFT checkpoint (8B model)
MODEL_PATH="OneThink/OneThinker-SFT-Qwen3-8B"
TP_SIZE=2            # Tensor parallel size for 8B model
ROLLOUT_BS=32         # Rollout batch size (adjusted for 8B model)
GLOBAL_BS=8           # Actor global batch size (adjusted for 8B model)

# ============================================================
# Paths
# ============================================================
EASYR1_DIR="/weka/lensch/lhr294/SAM3_VLM/OneThinker/EasyR1"
PROJECT_ROOT="/weka/lensch/lhr294/SAM3_VLM"
RAY_TMPDIR="${PROJECT_ROOT}/.ray_tmp"
export PYTHONPATH="${EASYR1_DIR}:${PYTHONPATH}"

# Training data
TRAIN_FILE="${PROJECT_ROOT}/OneThinker/sam3_tracking_data/tracking_verification_train_split.json"
VAL_FILE="${PROJECT_ROOT}/OneThinker/sam3_tracking_data/tracking_verification_val.json"
# Image directory - images should be in images/ subdirectory
IMAGE_DIR="${PROJECT_ROOT}/OneThinker/sam3_tracking_data/images"

# Verify image directory exists
if [ ! -d "${IMAGE_DIR}" ]; then
    echo "ERROR: Image directory not found: ${IMAGE_DIR}"
    echo "Please create the directory and place image files there before running training."
    exit 1
fi

# Checkpoints
CKPT_DIR="${PROJECT_ROOT}/OneThinker/checkpoints/tracking_verification_ema_grpo"

# Reward function (absolute path so Ray workers find it)
REWARD_FUNCTION="${EASYR1_DIR}/verl/reward_function/tracking_verification_reward.py:compute_score"

# ============================================================
# Training hyperparameters (adjusted for 8B model with 2x H100 80GB)
# ============================================================
project_name='sam3_vlm_tracking'
exp_name='tracking_verification_ema_grpo'

MB_PER_UPDATE=1      # Micro batch per device for update (1 to reduce activation memory during backward)
MB_PER_EXP=2         # Micro batch per device for experience
N_GPUS_PER_NODE=2    # 2 GPUs for TP=2
NNODES=1

# --- LoRA config ---
LORA_RANK=64         # Set to 0 to disable LoRA
LORA_LR=1e-5         # Higher LR for LoRA

# Create directories
mkdir -p "${PROJECT_ROOT}/logs"
mkdir -p "${CKPT_DIR}"
mkdir -p "${RAY_TMPDIR}"
mkdir -p "${HF_HOME}"

# Bind mounts for Singularity
BIND_MOUNTS="--bind /weka"

# Change to EasyR1 directory
cd "${EASYR1_DIR}"

# ============================================================
# Launch training with Singularity
# ============================================================
${SCMD} exec --nv --cleanenv \
    --bind /weka \
    --pwd "${EASYR1_DIR}" \
    --env PYTHONPATH="${EASYR1_DIR}" \
    --env USER=lhr294 \
    --env CUDA_VISIBLE_DEVICES=0,1 \
    --env TMPDIR="${RAY_TMPDIR}" \
    --env RAY_TMPDIR="${RAY_TMPDIR}" \
    --env MALLOC_TRIM_THRESHOLD_=0 \
    --env PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True \
    --env VLLM_WORKER_MULTIPROC_METHOD=spawn \
    --env NCCL_DEBUG=INFO \
    --env NCCL_IB_DISABLE=0 \
    --env NCCL_SOCKET_IFNAME=^docker0,lo \
    --env DECORD_EOF_RETRY_MAX=2048001 \
    --env WANDB_API_KEY="${WANDB_API_KEY}" \
    --env WANDB_ENTITY="${WANDB_ENTITY}" \
    --env HF_HOME="${HF_HOME}" \
    --env HF_HUB_ENABLE_HF_TRANSFER=1 \
    "${SIF}" \
    python3 -m verl.trainer.main \
    config=examples/tracking_verification_ema_grpo.yaml \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.image_dir="${IMAGE_DIR}" \
    worker.reward.reward_function="${REWARD_FUNCTION}" \
    worker.reward.reward_function_kwargs='{"viz_dir":"'"${CKPT_DIR}/viz"'","viz_every_n_calls":5,"viz_max_samples":8}' \
    data.rollout_batch_size="${ROLLOUT_BS}" \
    worker.actor.global_batch_size="${GLOBAL_BS}" \
    worker.actor.micro_batch_size_per_device_for_update="${MB_PER_UPDATE}" \
    worker.actor.micro_batch_size_per_device_for_experience="${MB_PER_EXP}" \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.trust_remote_code=true \
    worker.actor.model.lora.rank="${LORA_RANK}" \
    worker.actor.optim.lr="${LORA_LR}" \
    worker.actor.padding_free=true \
    worker.actor.optim.strategy=adamw_bf16 \
    worker.actor.offload.offload_optimizer=true \
    worker.rollout.n=8 \
    worker.rollout.tensor_parallel_size="${TP_SIZE}" \
    worker.rollout.gpu_memory_utilization=0.5 \
    worker.rollout.enforce_eager=false \
    algorithm.online_filtering=false \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=100 \
    trainer.save_checkpoint_path="${CKPT_DIR}"
