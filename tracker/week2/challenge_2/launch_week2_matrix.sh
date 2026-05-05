#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./launch_week2_matrix.sh baseline [--submit]
  ./launch_week2_matrix.sh pilot [--submit]
  ./launch_week2_matrix.sh profiler [--submit]

Behavior:
  - Generates one sbatch script per matrix row under ./generated/<mode>/
  - Does not submit unless --submit is passed

Environment overrides:
  SBATCH_ACCOUNT   SLURM account to use in generated scripts (default: lsaie-ss26)
  SBATCH_TIME      Wall clock limit for throughput jobs (default: 00:30:00)
  PROFILE_TIME     Wall clock limit for profiler jobs (default: 00:30:00)
  MODEL_PRESET     One of: 32b, 8b (default: 32b)
  PILOT_SEQ_LEN    Override pilot sequence length
EOF
}

MODE=${1:-}
SUBMIT=${2:-}

if [[ -z "$MODE" ]]; then
    usage
    exit 1
fi

if [[ "$MODE" != "baseline" && "$MODE" != "pilot" && "$MODE" != "profiler" ]]; then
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
SBATCH_TIME=${SBATCH_TIME:-00:30:00}
PROFILE_TIME=${PROFILE_TIME:-00:30:00}
MODEL_PRESET=${MODEL_PRESET:-32b}

SEQS=(4096 8192)
MBS_VALUES=(1 2)
BACKENDS=(auto flash fused unfused)

case "$MODEL_PRESET" in
    32b)
        NUM_LAYERS=64
        HIDDEN=5120
        FFN=27648
        HEADS=40
        KV_HEADS=8
        ENABLE_RECOMPUTE=true
        PILOT_SEQ_LEN_DEFAULT=2048
        JOB_PREFIX=wk2
        ;;
    8b)
        NUM_LAYERS=32
        HIDDEN=4096
        FFN=14336
        HEADS=32
        KV_HEADS=8
        ENABLE_RECOMPUTE=false
        PILOT_SEQ_LEN_DEFAULT=4096
        JOB_PREFIX=wk2-8b
        ;;
    *)
        echo "Unknown MODEL_PRESET: $MODEL_PRESET. Choose: 32b, 8b" >&2
        exit 1
        ;;
esac

PILOT_SEQ_LEN=${PILOT_SEQ_LEN:-$PILOT_SEQ_LEN_DEFAULT}

if [[ "$MODE" == "baseline" ]]; then
    TRAIN_ITERS=50
    WALL_TIME="$SBATCH_TIME"
    ENABLE_OVERLAP=true
    ENABLE_DISTRIBUTED_OPTIMIZER=true
elif [[ "$MODE" == "pilot" ]]; then
    TRAIN_ITERS=50
    WALL_TIME="$SBATCH_TIME"
    ENABLE_OVERLAP=false
    ENABLE_DISTRIBUTED_OPTIMIZER=true
else
    TRAIN_ITERS=20
    WALL_TIME="$PROFILE_TIME"
    ENABLE_OVERLAP=true
    ENABLE_DISTRIBUTED_OPTIMIZER=true
fi

write_job() {
    local run_id="$1"
    local seq_len="$2"
    local mbs="$3"
    local gbs="$4"
    local backend="$5"
    local train_iters="$6"
    local use_profiler="$7"
    local profile_step_start="$8"
    local profile_step_end="$9"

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
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/week2/${run_id}
TENSORBOARD_DIR=\$RUN_SCRATCH_DIR/tensorboard

mkdir -p logs "\$RUN_SCRATCH_DIR" "\$TENSORBOARD_DIR" "\$DATASET_CACHE_DIR"

cd "\$MEGATRON_LM_DIR"
flock "\$MEGATRON_LM_DIR/.git-lock" bash -c "cd \$MEGATRON_LM_DIR && git checkout -- . && git apply \$WORKDIR/patches/*.patch"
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
    --train-iters ${train_iters}
    --log-interval 1
    --eval-interval ${train_iters}
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval ${train_iters}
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

PROFILER_ARGS=()
if ${use_profiler}; then
    PROFILER_ARGS+=(
        --profile
        --use-pytorch-profiler
        --profile-step-start ${profile_step_start}
        --profile-step-end ${profile_step_end}
        --profile-ranks 0
    )
fi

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

if [[ "$MODE" == "baseline" ]]; then
    for seq_len in "${SEQS[@]}"; do
        for mbs in "${MBS_VALUES[@]}"; do
            for backend in "${BACKENDS[@]}"; do
                run_id="${JOB_PREFIX}-s${seq_len}-mbs${mbs}-${backend}"
                write_job "$run_id" "$seq_len" "$mbs" "$mbs" "$backend" "$TRAIN_ITERS" "false" "" ""
            done
        done
    done
elif [[ "$MODE" == "pilot" ]]; then
    write_job "${JOB_PREFIX}-pilot-s${PILOT_SEQ_LEN}-mbs1-auto" "$PILOT_SEQ_LEN" "1" "1" "auto" "$TRAIN_ITERS" "false" "" ""
    write_job "${JOB_PREFIX}-pilot-s${PILOT_SEQ_LEN}-mbs1-flash" "$PILOT_SEQ_LEN" "1" "1" "flash" "$TRAIN_ITERS" "false" "" ""
else
    for backend in "${BACKENDS[@]}"; do
        run_id="${JOB_PREFIX}-prof-s4096-mbs1-${backend}"
        write_job "$run_id" "4096" "1" "1" "$backend" "$TRAIN_ITERS" "true" "10" "12"
    done
fi
