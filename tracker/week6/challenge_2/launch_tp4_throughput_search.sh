#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./launch_tp4_throughput_search.sh fit-ladder [--submit]
  ./launch_tp4_throughput_search.sh backend-compare [--submit]
  ./launch_tp4_throughput_search.sh runtime-ablation [--submit]
  ./launch_tp4_throughput_search.sh data-pipeline [--submit]
  ./launch_tp4_throughput_search.sh confirm [--submit]

Behavior:
  - Generates one sbatch script per run under ./generated/<mode>/
  - Does not submit unless --submit is passed

Environment overrides:
  SBATCH_ACCOUNT       Slurm account (default: lsaie-ss26)
  SBATCH_TIME          Wall clock limit (default: 01:00:00)
  MODEL_PRESET         Only 8b is supported (default: 8b)
  BACKEND_SHAPES       Space-separated seq:mbs list for backend-compare
                       (example: "4096:12 8192:3")
  RUNTIME_SEQ          Seq length for runtime-ablation
  RUNTIME_MBS          Microbatch for runtime-ablation
  RUNTIME_BACKEND      Backend for runtime-ablation (default: fused)
  GENERATE_DISTOPT_OFF Generate distopt-off runtime job (default: false)
  DATA_SEQ             Seq length for data-pipeline (default: 8192)
  DATA_MBS             Microbatch for data-pipeline (default: 2)
  DATA_BACKEND         Backend for data-pipeline (default: fused)
  CONFIRM_SEQ          Seq length for confirm
  CONFIRM_MBS          Microbatch for confirm
  CONFIRM_BACKEND      Backend for confirm (default: fused)
  CONFIRM_VARIANT      Variant for confirm (default: default)
EOF
}

MODE=${1:-}
SUBMIT=${2:-}

if [[ -z "$MODE" ]]; then
    usage
    exit 1
fi

case "$MODE" in
    fit-ladder|backend-compare|runtime-ablation|data-pipeline|confirm) ;;
    *)
        echo "Unknown mode: $MODE" >&2
        usage
        exit 1
        ;;
esac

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
SBATCH_TIME=${SBATCH_TIME:-01:00:00}
MODEL_PRESET=${MODEL_PRESET:-8b}

if [[ "$MODEL_PRESET" != "8b" ]]; then
    echo "This TP4 throughput search intentionally supports only MODEL_PRESET=8b." >&2
    exit 1
fi

NUM_LAYERS=32
HIDDEN=4096
FFN=14336
HEADS=32
KV_HEADS=8
JOB_PREFIX=wk6-8b
DATALOADER_TYPE=${DATALOADER_TYPE:-single}
NUM_WORKERS=${NUM_WORKERS:-1}
ENABLE_FAST_CACHE_LOAD=${ENABLE_FAST_CACHE_LOAD:-false}
ENABLE_DEFER_NPY_INDEX_MMAP=${ENABLE_DEFER_NPY_INDEX_MMAP:-false}
USE_MOCK_DATA=${USE_MOCK_DATA:-false}

variant_blocks() {
    local variant="$1"
    case "$variant" in
        default)
            ENABLE_OVERLAP=true
            ENABLE_DISTRIBUTED_OPTIMIZER=true
            CUDA_GRAPH_BLOCK='CUDA_GRAPH_ARGS=()'
            CUDA_GRAPH_ENV_BLOCK=''
            ;;
        te-attn-cg)
            ENABLE_OVERLAP=true
            ENABLE_DISTRIBUTED_OPTIMIZER=true
            CUDA_GRAPH_BLOCK=$'CUDA_GRAPH_ARGS=(\n    --cuda-graph-impl transformer_engine\n    --cuda-graph-scope attn\n    --cuda-graph-warmup-steps 5\n)'
            CUDA_GRAPH_ENV_BLOCK='export NCCL_GRAPH_REGISTER=0'
            ;;
        te-layer-cg)
            ENABLE_OVERLAP=true
            ENABLE_DISTRIBUTED_OPTIMIZER=true
            CUDA_GRAPH_BLOCK=$'CUDA_GRAPH_ARGS=(\n    --cuda-graph-impl transformer_engine\n    --cuda-graph-warmup-steps 5\n)'
            CUDA_GRAPH_ENV_BLOCK='export NCCL_GRAPH_REGISTER=0'
            ;;
        overlap-off)
            ENABLE_OVERLAP=false
            ENABLE_DISTRIBUTED_OPTIMIZER=true
            CUDA_GRAPH_BLOCK='CUDA_GRAPH_ARGS=()'
            CUDA_GRAPH_ENV_BLOCK=''
            ;;
        distopt-off)
            ENABLE_OVERLAP=false
            ENABLE_DISTRIBUTED_OPTIMIZER=false
            CUDA_GRAPH_BLOCK='CUDA_GRAPH_ARGS=()'
            CUDA_GRAPH_ENV_BLOCK=''
            ;;
        *)
            echo "Unknown variant: $variant" >&2
            exit 1
            ;;
    esac
}

write_job() {
    local run_id="$1"
    local seq_len="$2"
    local mbs="$3"
    local backend="$4"
    local train_iters="$5"
    local variant="$6"

    variant_blocks "$variant"

    local data_source_block
    if [[ "$USE_MOCK_DATA" == "true" ]]; then
        data_source_block='    --mock-data'
    else
        data_source_block='    --data-path "$DATA_PREFIX"
    --data-cache-path "$DATASET_CACHE_DIR"
    --split 99,1,0'
        if [[ "$ENABLE_FAST_CACHE_LOAD" == "true" ]]; then
            data_source_block+=$'\n    --dataloader-fast-cache-load'
        fi
        if [[ "$ENABLE_DEFER_NPY_INDEX_MMAP" == "true" ]]; then
            data_source_block+=$'\n    --dataloader-defer-npy-index-mmap'
        fi
    fi

    local sbatch_path="$GENERATED_DIR/${run_id}.sbatch"
    cat >"$sbatch_path" <<EOF
#!/bin/bash
#SBATCH --account=${SBATCH_ACCOUNT}
#SBATCH --time=${SBATCH_TIME}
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
echo "RUN_ID: ${run_id}"
echo "RUN_VARIANT: ${variant}"

WORKDIR=$(printf '%q' "$REPO_ROOT")
MEGATRON_LM_DIR=\$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/cache
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/week6/${run_id}
TENSORBOARD_DIR=\$RUN_SCRATCH_DIR/tensorboard

mkdir -p logs "\$RUN_SCRATCH_DIR" "\$TENSORBOARD_DIR" "\$DATASET_CACHE_DIR"

cd "\$MEGATRON_LM_DIR"
flock "\$MEGATRON_LM_DIR/.git-lock" bash -c "cd \"\$MEGATRON_LM_DIR\" && if git apply --check \"\$WORKDIR\"/patches/*.patch; then git apply \"\$WORKDIR\"/patches/*.patch; elif git apply --reverse --check \"\$WORKDIR\"/patches/*.patch; then echo 'Megatron patches already applied'; else echo 'Megatron patches could not be applied cleanly'; git status --short; exit 1; fi"
export PYTHONPATH=\$MEGATRON_LM_DIR\${PYTHONPATH:+:\$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
${CUDA_GRAPH_ENV_BLOCK}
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
    --global-batch-size ${mbs}
    --train-iters ${train_iters}
    --log-interval 1
    --eval-interval ${train_iters}
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type ${DATALOADER_TYPE}
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval ${train_iters}
)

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
${data_source_block}
    --num-workers ${NUM_WORKERS}
)

${CUDA_GRAPH_BLOCK}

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
    \${REGULARIZATION_ARGS[@]} \\
    \${LEARNING_RATE_ARGS[@]} \\
    \${INITIALIZATION_ARGS[@]} \\
    \${MIXED_PRECISION_ARGS[@]} \\
    \${DISTRIBUTED_ARGS[@]} \\
    \${ATTENTION_ARGS[@]} \\
    \${LOGGING_ARGS[@]} \\
    \${TOKENIZER_ARGS[@]} \\
    \${DATA_ARGS[@]} \\
    \${CUDA_GRAPH_ARGS[@]}"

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

write_shape_jobs() {
    local prefix="$1"
    local train_iters="$2"
    local backend="$3"
    local variant="$4"
    shift 4
    local shape
    for shape in "$@"; do
        local seq_len="${shape%%:*}"
        local mbs="${shape##*:}"
        local run_id="${JOB_PREFIX}-${prefix}-s${seq_len}-mbs${mbs}-${backend}-${variant}"
        write_job "$run_id" "$seq_len" "$mbs" "$backend" "$train_iters" "$variant"
    done
}

case "$MODE" in
    fit-ladder)
        write_job "${JOB_PREFIX}-fit-control-s8192-mbs2-fused-default" 8192 2 fused 35 default
        write_shape_jobs fit 35 fused default "4096:4" "4096:8" "4096:12" "4096:16"
        write_shape_jobs fit 35 fused default "8192:3" "8192:4"
        write_shape_jobs fit 35 fused default "12288:2"
        ;;
    backend-compare)
        BACKEND_SHAPES=${BACKEND_SHAPES:-}
        if [[ -z "$BACKEND_SHAPES" ]]; then
            echo "Set BACKEND_SHAPES, e.g. BACKEND_SHAPES=\"4096:12 8192:3\"" >&2
            exit 1
        fi
        for shape in $BACKEND_SHAPES; do
            seq_len="${shape%%:*}"
            mbs="${shape##*:}"
            write_job "${JOB_PREFIX}-backend-s${seq_len}-mbs${mbs}-auto-default" "$seq_len" "$mbs" auto 100 default
            write_job "${JOB_PREFIX}-backend-s${seq_len}-mbs${mbs}-fused-default" "$seq_len" "$mbs" fused 100 default
            if [[ "$seq_len" == "4096" ]]; then
                write_job "${JOB_PREFIX}-backend-s${seq_len}-mbs${mbs}-flash-default" "$seq_len" "$mbs" flash 100 default
            fi
        done
        ;;
    runtime-ablation)
        RUNTIME_SEQ=${RUNTIME_SEQ:?Set RUNTIME_SEQ for runtime-ablation}
        RUNTIME_MBS=${RUNTIME_MBS:?Set RUNTIME_MBS for runtime-ablation}
        RUNTIME_BACKEND=${RUNTIME_BACKEND:-fused}
        write_job "${JOB_PREFIX}-runtime-s${RUNTIME_SEQ}-mbs${RUNTIME_MBS}-${RUNTIME_BACKEND}-default" "$RUNTIME_SEQ" "$RUNTIME_MBS" "$RUNTIME_BACKEND" 100 default
        write_job "${JOB_PREFIX}-runtime-s${RUNTIME_SEQ}-mbs${RUNTIME_MBS}-${RUNTIME_BACKEND}-te-attn-cg" "$RUNTIME_SEQ" "$RUNTIME_MBS" "$RUNTIME_BACKEND" 100 te-attn-cg
        write_job "${JOB_PREFIX}-runtime-s${RUNTIME_SEQ}-mbs${RUNTIME_MBS}-${RUNTIME_BACKEND}-te-layer-cg" "$RUNTIME_SEQ" "$RUNTIME_MBS" "$RUNTIME_BACKEND" 100 te-layer-cg
        write_job "${JOB_PREFIX}-runtime-s${RUNTIME_SEQ}-mbs${RUNTIME_MBS}-${RUNTIME_BACKEND}-overlap-off" "$RUNTIME_SEQ" "$RUNTIME_MBS" "$RUNTIME_BACKEND" 100 overlap-off
        if [[ "${GENERATE_DISTOPT_OFF:-false}" == "true" ]]; then
            write_job "${JOB_PREFIX}-runtime-s${RUNTIME_SEQ}-mbs${RUNTIME_MBS}-${RUNTIME_BACKEND}-distopt-off" "$RUNTIME_SEQ" "$RUNTIME_MBS" "$RUNTIME_BACKEND" 100 distopt-off
        fi
        ;;
    data-pipeline)
        DATA_SEQ=${DATA_SEQ:-8192}
        DATA_MBS=${DATA_MBS:-2}
        DATA_BACKEND=${DATA_BACKEND:-fused}

        DATALOADER_TYPE=single
        NUM_WORKERS=2
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w2" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=3
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w3" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=4
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w4" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=5
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w5" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=8
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w8" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=cyclic
        NUM_WORKERS=4
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-cyclic-w4" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=4
        ENABLE_FAST_CACHE_LOAD=true
        ENABLE_DEFER_NPY_INDEX_MMAP=true
        USE_MOCK_DATA=false
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-single-w4-cache" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default

        DATALOADER_TYPE=single
        NUM_WORKERS=1
        ENABLE_FAST_CACHE_LOAD=false
        ENABLE_DEFER_NPY_INDEX_MMAP=false
        USE_MOCK_DATA=true
        write_job "${JOB_PREFIX}-data-s${DATA_SEQ}-mbs${DATA_MBS}-${DATA_BACKEND}-mock-w1" "$DATA_SEQ" "$DATA_MBS" "$DATA_BACKEND" 100 default
        ;;
    confirm)
        CONFIRM_SEQ=${CONFIRM_SEQ:?Set CONFIRM_SEQ for confirm}
        CONFIRM_MBS=${CONFIRM_MBS:?Set CONFIRM_MBS for confirm}
        CONFIRM_BACKEND=${CONFIRM_BACKEND:-fused}
        CONFIRM_VARIANT=${CONFIRM_VARIANT:-default}
        write_job "${JOB_PREFIX}-confirm-r1-s${CONFIRM_SEQ}-mbs${CONFIRM_MBS}-${CONFIRM_BACKEND}-${CONFIRM_VARIANT}" "$CONFIRM_SEQ" "$CONFIRM_MBS" "$CONFIRM_BACKEND" 150 "$CONFIRM_VARIANT"
        write_job "${JOB_PREFIX}-confirm-r2-s${CONFIRM_SEQ}-mbs${CONFIRM_MBS}-${CONFIRM_BACKEND}-${CONFIRM_VARIANT}" "$CONFIRM_SEQ" "$CONFIRM_MBS" "$CONFIRM_BACKEND" 150 "$CONFIRM_VARIANT"
        ;;
esac
