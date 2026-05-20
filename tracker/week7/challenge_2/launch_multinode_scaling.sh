#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./launch_multinode_scaling.sh stage1 [--submit]
  ./launch_multinode_scaling.sh custom [--submit]

Behavior:
  - Generates one sbatch script per run under ./generated/<mode>/
  - Does not submit unless --submit is passed

Environment overrides:
  SBATCH_ACCOUNT  Slurm account (default: lsaie-ss26)
  SBATCH_TIME     Wall clock limit (default: 01:00:00)
  NNODES          Number of nodes for custom mode (default: 1)
  TP              Tensor parallel size for custom mode (default: 4)
  PP              Pipeline parallel size for custom mode (default: 1)
  MBS             Micro batch size for custom mode (default: 2)
  GBS             Global batch size for custom mode (default: MBS * DP)
  SEQ             Sequence length (default: 8192)
  BACKEND         Attention backend (default: fused)
  TRAIN_ITERS     Training iterations (default: 100)
  RUN_TAG         Custom run tag (default: derived from shape)
  WANDB_PROJECT   W&B project when WANDB_API_KEY is set (default: gipfelsturm-week7)
  WANDB_ENTITY    Optional W&B entity
  WANDB_EXP_NAME  Optional W&B experiment name prefix
EOF
}

MODE=${1:-}
SUBMIT=${2:-}

if [[ -z "$MODE" ]]; then
    usage
    exit 1
fi

case "$MODE" in
    stage1|custom) ;;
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
SEQ_DEFAULT=${SEQ:-8192}
BACKEND_DEFAULT=${BACKEND:-fused}
TRAIN_ITERS_DEFAULT=${TRAIN_ITERS:-100}

NUM_LAYERS=32
HIDDEN=4096
FFN=14336
HEADS=32
KV_HEADS=8
JOB_PREFIX=wk7-8b
DATALOADER_TYPE=single
NUM_WORKERS=4

is_positive_int() {
    local value="$1"
    [[ "$value" =~ ^[1-9][0-9]*$ ]]
}

require_positive_int() {
    local name="$1"
    local value="$2"
    if ! is_positive_int "$value"; then
        echo "$name must be a positive integer, got: $value" >&2
        exit 1
    fi
}

validate_backend() {
    local backend="$1"
    case "$backend" in
        auto|flash|fused|unfused|local) ;;
        *)
            echo "BACKEND must be one of auto, flash, fused, unfused, local; got: $backend" >&2
            exit 1
            ;;
    esac
}

validate_run_tag() {
    local run_tag="$1"
    if [[ ! "$run_tag" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "RUN_TAG may contain only letters, numbers, dot, underscore, and dash; got: $run_tag" >&2
        exit 1
    fi
}

validate_config() {
    local run_id="$1"
    local nnodes="$2"
    local tp="$3"
    local pp="$4"
    local mbs="$5"
    local gbs="$6"
    local seq="$7"
    local backend="$8"
    local train_iters="$9"

    require_positive_int NNODES "$nnodes"
    require_positive_int TP "$tp"
    require_positive_int PP "$pp"
    require_positive_int MBS "$mbs"
    require_positive_int GBS "$gbs"
    require_positive_int SEQ "$seq"
    require_positive_int TRAIN_ITERS "$train_iters"
    validate_backend "$backend"

    local world_size=$((nnodes * 4))
    local model_parallel_size=$((tp * pp))
    if (( world_size % model_parallel_size != 0 )); then
        echo "$run_id invalid: WORLD_SIZE=$world_size is not divisible by TP*PP=$model_parallel_size" >&2
        exit 1
    fi

    local dp=$((world_size / model_parallel_size))
    local microbatch_denominator=$((mbs * dp))
    if (( gbs % microbatch_denominator != 0 )); then
        echo "$run_id invalid: GBS=$gbs is not divisible by MBS*DP=$microbatch_denominator" >&2
        exit 1
    fi

    if (( NUM_LAYERS % pp != 0 )); then
        echo "$run_id invalid: num_layers=$NUM_LAYERS is not divisible by PP=$pp" >&2
        exit 1
    fi
    if (( HIDDEN % tp != 0 )); then
        echo "$run_id invalid: hidden_size=$HIDDEN is not divisible by TP=$tp" >&2
        exit 1
    fi
    if (( FFN % tp != 0 )); then
        echo "$run_id invalid: ffn_hidden_size=$FFN is not divisible by TP=$tp" >&2
        exit 1
    fi
    if (( HEADS % tp != 0 )); then
        echo "$run_id invalid: num_attention_heads=$HEADS is not divisible by TP=$tp" >&2
        exit 1
    fi
    if (( KV_HEADS % tp != 0 )); then
        echo "$run_id invalid: num_query_groups=$KV_HEADS is not divisible by TP=$tp" >&2
        exit 1
    fi
}

write_job() {
    local run_tag="$1"
    local nnodes="$2"
    local tp="$3"
    local pp="$4"
    local mbs="$5"
    local gbs="$6"
    local seq="$7"
    local backend="$8"
    local train_iters="$9"

    validate_run_tag "$run_tag"
    local world_size=$((nnodes * 4))
    local dp=$((world_size / (tp * pp)))
    local pipeline_microbatches=$((gbs / (mbs * dp)))
    local run_id="${JOB_PREFIX}-${run_tag}-n${nnodes}-tp${tp}-pp${pp}-dp${dp}-s${seq}-mbs${mbs}-gbs${gbs}-${backend}"

    validate_config "$run_id" "$nnodes" "$tp" "$pp" "$mbs" "$gbs" "$seq" "$backend" "$train_iters"

    local sbatch_path="$GENERATED_DIR/${run_id}.sbatch"
    cat >"$sbatch_path" <<EOF
#!/bin/bash
#SBATCH --account=${SBATCH_ACCOUNT}
#SBATCH --time=${SBATCH_TIME}
#SBATCH --job-name=${run_id}
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --nodes=${nnodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --no-requeue

set -euo pipefail

echo "START TIME: \$(date)"
echo "RUN_ID: ${run_id}"
echo "RUN_VARIANT: ${run_tag}"
echo "RUN_NNODES: ${nnodes}"
echo "RUN_WORLD_SIZE: ${world_size}"
echo "RUN_TP: ${tp}"
echo "RUN_PP: ${pp}"
echo "RUN_DP: ${dp}"
echo "RUN_MBS: ${mbs}"
echo "RUN_GBS: ${gbs}"
echo "RUN_SEQ: ${seq}"
echo "RUN_BACKEND: ${backend}"
echo "RUN_PIPELINE_MICROBATCHES: ${pipeline_microbatches}"

WORKDIR=$(printf '%q' "$REPO_ROOT")
MEGATRON_LM_DIR=\$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/cache
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/\$USER/gipfelsturm/week7/${run_id}
TENSORBOARD_DIR=\$RUN_SCRATCH_DIR/tensorboard
WANDB_SAVE_DIR=\$RUN_SCRATCH_DIR/wandb
WANDB_PROJECT=\${WANDB_PROJECT:-gipfelsturm-week7}
WANDB_ENTITY=\${WANDB_ENTITY:-}
WANDB_EXP_NAME=\${WANDB_EXP_NAME:-${run_id}-\${SLURM_JOB_ID:-nojob}}

NNODES=${nnodes}
WORLD_SIZE=${world_size}
TP=${tp}
PP=${pp}
DP=${dp}
MBS=${mbs}
GBS=${gbs}
SEQ=${seq}
BACKEND=${backend}
TRAIN_ITERS=${train_iters}
PIPELINE_MICROBATCHES=${pipeline_microbatches}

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
export OMP_NUM_THREADS=\$((SLURM_CPUS_PER_TASK/4))
MASTER_ADDR=\$(scontrol show hostnames "\$SLURM_NODELIST" | head -n 1)
MASTER_PORT=\${MASTER_PORT:-25678}

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --main-grads-dtype bf16
    --use-precision-aware-optimizer
)

MODEL_ARGS=(
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN}
    --ffn-hidden-size ${FFN}
    --num-attention-heads ${HEADS}
    --group-query-attention
    --num-query-groups ${KV_HEADS}
    --max-position-embeddings \$SEQ
    --position-embedding-type rope
    --normalization RMSNorm
    --swiglu
    --untie-embeddings-and-output-weights
    --seq-length \$SEQ
)

TRAINING_ARGS=(
    --micro-batch-size \$MBS
    --global-batch-size \$GBS
    --train-iters \$TRAIN_ITERS
    --log-interval 1
    --eval-interval \$TRAIN_ITERS
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type ${DATALOADER_TYPE}
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval \$TRAIN_ITERS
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
    --tensor-model-parallel-size \$TP
    --pipeline-model-parallel-size \$PP
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

if (( TP > 1 )); then
    DISTRIBUTED_ARGS+=(
        --sequence-parallel
    )
fi

ATTENTION_ARGS=(
    --attention-backend \$BACKEND
)

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --log-world-size-to-tensorboard
    --tensorboard-dir "\$TENSORBOARD_DIR"
)

WANDB_ARGS=()
if [[ -n "\${WANDB_API_KEY:-}" ]]; then
    mkdir -p "\$WANDB_SAVE_DIR"
    if [[ "\${WANDB_MODE:-}" == "disabled" ]]; then
        unset WANDB_MODE
    fi
    export WANDB_MODE=\${WANDB_MODE:-online}
    echo "[\$(date)] WANDB enabled: project=\$WANDB_PROJECT exp=\$WANDB_EXP_NAME"
    WANDB_ARGS+=(
        --wandb-save-dir "\$WANDB_SAVE_DIR"
        --wandb-project "\$WANDB_PROJECT"
        --wandb-exp-name "\$WANDB_EXP_NAME"
    )
    if [[ -n "\$WANDB_ENTITY" ]]; then
        WANDB_ARGS+=(--wandb-entity "\$WANDB_ENTITY")
    fi
else
    export WANDB_MODE=disabled
    echo "[\$(date)] WANDB disabled: WANDB_API_KEY is not set."
fi

TOKENIZER_ARGS=(
    --tokenizer-type GPT2BPETokenizer
    --vocab-file "\$WORKDIR/data/gpt2-vocab.json"
    --merge-file "\$WORKDIR/data/gpt2-merges.txt"
)

DATA_ARGS=(
    --data-path "\$DATA_PREFIX"
    --data-cache-path "\$DATASET_CACHE_DIR"
    --split 99,1,0
    --num-workers ${NUM_WORKERS}
)

TORCHRUN_ARGS=(
    --nproc-per-node 4
    --nnodes \$NNODES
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
    \${WANDB_ARGS[@]} \\
    \${TOKENIZER_ARGS[@]} \\
    \${DATA_ARGS[@]}"

echo "CMD: \$TRAINING_CMD"
srun -lu --mpi=pmix --network=disable_rdzv_get --environment=alps3 --cpus-per-task \$SLURM_CPUS_PER_TASK --wait 60 bash -c "numactl --membind=0-3 \$TRAINING_CMD"

echo "END TIME: \$(date)"
EOF

    echo "generated $sbatch_path"
    if [[ "$SUBMIT" == "--submit" ]]; then
        sbatch "$sbatch_path"
    fi
}

default_gbs_for_shape() {
    local nnodes="$1"
    local tp="$2"
    local pp="$3"
    local mbs="$4"

    require_positive_int NNODES "$nnodes"
    require_positive_int TP "$tp"
    require_positive_int PP "$pp"
    require_positive_int MBS "$mbs"

    local world_size=$((nnodes * 4))
    local model_parallel_size=$((tp * pp))
    if (( world_size % model_parallel_size != 0 )); then
        printf '%s\n' "$mbs"
        return 0
    fi
    local dp=$((world_size / model_parallel_size))
    printf '%s\n' "$((mbs * dp))"
}

case "$MODE" in
    stage1)
        write_job stage1-baseline 1 4 1 2 2 "$SEQ_DEFAULT" "$BACKEND_DEFAULT" "$TRAIN_ITERS_DEFAULT"
        write_job stage1-lower-tp 1 2 1 2 4 "$SEQ_DEFAULT" "$BACKEND_DEFAULT" "$TRAIN_ITERS_DEFAULT"
        write_job stage1-pp-fit 1 1 4 1 16 "$SEQ_DEFAULT" "$BACKEND_DEFAULT" "$TRAIN_ITERS_DEFAULT"
        ;;
    custom)
        NNODES=${NNODES:-1}
        TP=${TP:-4}
        PP=${PP:-1}
        MBS=${MBS:-2}
        SEQ=${SEQ:-8192}
        BACKEND=${BACKEND:-fused}
        TRAIN_ITERS=${TRAIN_ITERS:-100}
        if [[ -z "${GBS:-}" ]]; then
            GBS=$(default_gbs_for_shape "$NNODES" "$TP" "$PP" "$MBS")
        fi
        RUN_TAG=${RUN_TAG:-custom}
        write_job "$RUN_TAG" "$NNODES" "$TP" "$PP" "$MBS" "$GBS" "$SEQ" "$BACKEND" "$TRAIN_ITERS"
        ;;
esac
