#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./launch_backend_probe.sh seq12288-profile [--submit]
  ./launch_backend_probe.sh fallback8192-profile [--submit]

Behavior:
  - Generates one sbatch script per backend under ./generated/<mode>/
  - Does not submit unless --submit is passed

Environment overrides:
  SBATCH_ACCOUNT  SLURM account to use in generated scripts (default: lsaie-ss26)
  PROFILE_TIME    Wall clock limit for profiler jobs (default: 00:45:00)
  MODEL_PRESET    Only 8b is supported for this probe (default: 8b)
EOF
}

MODE=${1:-}
SUBMIT=${2:-}

if [[ -z "$MODE" ]]; then
    usage
    exit 1
fi

if [[ "$MODE" != "seq12288-profile" && "$MODE" != "fallback8192-profile" ]]; then
    echo "Unknown mode: $MODE" >&2
    usage
    exit 1
fi

if [[ -n "$SUBMIT" && "$SUBMIT" != "--submit" ]]; then
    echo "Unknown argument: $SUBMIT" >&2
    usage
    exit 1
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

find_repo_root() {
    local dir="$1"
    while [[ "$dir" != "/" ]]; do
        if [[ -d "$dir/Megatron-LM" && -d "$dir/patches" ]]; then
            printf '%s\n' "$dir"
            return 0
        fi
        if [[ -d "$dir/gipfelsturm/Megatron-LM" && -d "$dir/gipfelsturm/patches" ]]; then
            printf '%s\n' "$dir/gipfelsturm"
            return 0
        fi
        dir=$(dirname "$dir")
    done
    return 1
}

REPO_ROOT=$(find_repo_root "$SCRIPT_DIR") || {
    echo "Could not resolve Gipfelsturm repo root from $SCRIPT_DIR" >&2
    exit 1
}

GENERATED_DIR="$SCRIPT_DIR/generated/$MODE"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$GENERATED_DIR" "$LOG_DIR"

cd "$SCRIPT_DIR"

SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-lsaie-ss26}
PROFILE_TIME=${PROFILE_TIME:-00:45:00}
MODEL_PRESET=${MODEL_PRESET:-8b}

if [[ "$MODEL_PRESET" != "8b" ]]; then
    echo "This backend probe intentionally supports only MODEL_PRESET=8b." >&2
    exit 1
fi

NUM_LAYERS=32
HIDDEN=4096
FFN=14336
HEADS=32
KV_HEADS=8
ENABLE_RECOMPUTE=false
ENABLE_OVERLAP=true
ENABLE_DISTRIBUTED_OPTIMIZER=true
TRAIN_ITERS=50
PROFILE_STEP_START=10
PROFILE_STEP_END=12
WALL_TIME="$PROFILE_TIME"
JOB_PREFIX=wk5-8b
BACKENDS=(auto fused flash)

case "$MODE" in
    seq12288-profile)
        RUN_SEQ_LEN=12288
        RUN_MBS=1
        RUN_GBS=1
        RUN_TAG=s12288-mbs1-prof
        ;;
    fallback8192-profile)
        RUN_SEQ_LEN=8192
        RUN_MBS=2
        RUN_GBS=2
        RUN_TAG=s8192-mbs2-prof
        ;;
esac

write_job() {
    local run_id="$1"
    local seq_len="$2"
    local mbs="$3"
    local gbs="$4"
    local backend="$5"

    local sbatch_path="$GENERATED_DIR/${run_id}.sbatch"

    cat >"$sbatch_path" <<EOF
#!/bin/bash
#SBATCH --account=${SBATCH_ACCOUNT}
#SBATCH --time=${WALL_TIME}
#SBATCH --job-name=${run_id}
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --no-requeue

set -euo pipefail

echo "START TIME: \$(date)"

WORKDIR=$(printf '%q' "$REPO_ROOT")
MEGATRON_LM_DIR=\$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/cache
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/week5/${run_id}
TENSORBOARD_DIR=\$RUN_SCRATCH_DIR/tensorboard

mkdir -p logs "\$RUN_SCRATCH_DIR" "\$TENSORBOARD_DIR" "\$DATASET_CACHE_DIR"

cd "\$MEGATRON_LM_DIR"
flock "\$MEGATRON_LM_DIR/.git-lock" bash -c "cd \"\$MEGATRON_LM_DIR\" && if git apply --check \"\$WORKDIR\"/patches/*.patch; then git apply \"\$WORKDIR\"/patches/*.patch; elif git apply --reverse --check \"\$WORKDIR\"/patches/*.patch; then echo 'Megatron patches already applied'; else echo 'Megatron patches could not be applied cleanly'; git status --short; exit 1; fi"
export PYTHONPATH=\$MEGATRON_LM_DIR\${PYTHONPATH:+:\$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TRITON_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/.inductor_cache
export OMP_NUM_THREADS=\$((SLURM_CPUS_PER_TASK/SLURM_GPUS_PER_NODE))
MASTER_ADDR=\$(hostname)
MASTER_PORT=25678

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
)

if ${ENABLE_DISTRIBUTED_OPTIMIZER}; then
    TRANSFORMER_ENGINE_ARGS+=(
        --main-grads-dtype bf16
        --use-precision-aware-optimizer
    )
fi

MODEL_ARGS=(
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN}
    --ffn-hidden-size ${FFN}
    --num-attention-heads ${HEADS}
    --group-query-attention
    --num-query-groups ${KV_HEADS}
    --max-position-embeddings ${seq_len}
    --position-embedding-type rope
    --normalization RMSNorm
    --swiglu
    --untie-embeddings-and-output-weights
    --seq-length ${seq_len}
)

TRAINING_ARGS=(
    --micro-batch-size ${mbs}
    --global-batch-size ${gbs}
    --train-iters ${TRAIN_ITERS}
    --log-interval 1
    --eval-interval ${TRAIN_ITERS}
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval ${TRAIN_ITERS}
)

RECOMPUTE_ARGS=()
if ${ENABLE_RECOMPUTE}; then
    RECOMPUTE_ARGS+=(
        --recompute-granularity selective
        --recompute-activations
        --recompute-modules core_attn
    )
fi

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

LEARNING_RATE_ARGS=(
    --lr 3e-4
    --lr-decay-style constant
    --lr-warmup-iters 10
)

INITIALIZATION_ARGS=(
    --seed 42
    --init-method-std 0.02
)

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 1
    --sequence-parallel
)

if ${ENABLE_DISTRIBUTED_OPTIMIZER}; then
    DISTRIBUTED_ARGS+=(
        --use-distributed-optimizer
    )
fi

if ${ENABLE_OVERLAP}; then
    DISTRIBUTED_ARGS+=(
        --overlap-grad-reduce
        --overlap-param-gather
    )
fi

ATTENTION_ARGS=(
    --attention-backend ${backend}
)

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --tensorboard-dir "\$TENSORBOARD_DIR"
)

TOKENIZER_ARGS=(
    --tokenizer-type GPT2BPETokenizer
    --vocab-file "\$WORKDIR/data/gpt2-vocab.json"
    --merge-file "\$WORKDIR/data/gpt2-merges.txt"
)

DATA_ARGS=(
    --data-path "\$DATA_PREFIX"
    --data-cache-path "\$DATASET_CACHE_DIR"
    --split 99,1,0
    --num-workers 1
)

PROFILER_ARGS=(
    --profile
    --use-pytorch-profiler
    --profile-step-start ${PROFILE_STEP_START}
    --profile-step-end ${PROFILE_STEP_END}
    --profile-ranks 0
)

TORCHRUN_ARGS=(
    --nproc-per-node \$SLURM_GPUS_PER_NODE
    --nnodes \$SLURM_NNODES
    --rdzv_endpoint \$MASTER_ADDR:\$MASTER_PORT
    --rdzv_backend c10d
    --max_restarts 0
    --tee 3
)

TRAINING_CMD="torchrun \${TORCHRUN_ARGS[@]} \$MEGATRON_LM_DIR/pretrain_gpt.py \\
    \${TRANSFORMER_ENGINE_ARGS[@]} \\
    \${MODEL_ARGS[@]} \\
    \${TRAINING_ARGS[@]} \\
    \${RECOMPUTE_ARGS[@]} \\
    \${REGULARIZATION_ARGS[@]} \\
    \${LEARNING_RATE_ARGS[@]} \\
    \${INITIALIZATION_ARGS[@]} \\
    \${MIXED_PRECISION_ARGS[@]} \\
    \${DISTRIBUTED_ARGS[@]} \\
    \${ATTENTION_ARGS[@]} \\
    \${LOGGING_ARGS[@]} \\
    \${TOKENIZER_ARGS[@]} \\
    \${DATA_ARGS[@]} \\
    \${PROFILER_ARGS[@]}"

export WANDB_MODE=disabled

echo "CMD: \$TRAINING_CMD"
srun -lu --mpi=pmix --network=disable_rdzv_get --environment=alps3 --cpus-per-task \$SLURM_CPUS_PER_TASK --wait 60 bash -c "numactl --membind=0-3 \$TRAINING_CMD"

echo "END TIME: \$(date)"
EOF

    echo "generated $sbatch_path"
    if [[ "$SUBMIT" == "--submit" ]]; then
        sbatch "$sbatch_path"
    fi
}

for backend in "${BACKENDS[@]}"; do
    run_id="${JOB_PREFIX}-${RUN_TAG}-${backend}"
    write_job "$run_id" "$RUN_SEQ_LEN" "$RUN_MBS" "$RUN_GBS" "$backend"
done
